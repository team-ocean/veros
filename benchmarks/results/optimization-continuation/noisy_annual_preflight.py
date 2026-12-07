"""Verify the complete annual response before a noisy global prediction pilot."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

os.environ.update(
    JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
    XLA_PYTHON_CLIENT_MEM_FRACTION="0.80",
    XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1",
)
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_triangular

from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response

root = Path(__file__).resolve().parent
directory = root / "noisy-annual-fixed-preflight-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


spec_path = root / "noisy-annual-prediction-specification.json"
spec = json.loads(spec_path.read_text())
assert spec["stage"] == "preflight_before_inference"
config = dict(spec["configuration"], artifact_directory=str(directory))
report = dict(
    status="running", stage="setup", producer=ref(__file__), specification=ref(spec_path),
    config=config, provenance=collect(config, source_directory=directory / "sources"),
    checks=[], derivative_samples=[], finite_changes=[], resource_samples=[],
    new_pilot_completed=False, completed_matrix_case=False,
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def check(name, passed, detail):
    report["checks"].append(dict(name=name, passed=bool(passed), detail=detail))
    save()
    if not passed:
        raise ValueError(name)


def memory(stage):
    device = jax.devices("gpu")[0]
    jax.effects_barrier()
    stats = device.memory_stats()
    shared = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"], text=True
    ).strip()
    report["resource_samples"].append(dict(stage=stage, device_statistics=stats,
                                           whole_GPU_used_free_MiB=shared))
    save()


def arrays(name, **values):
    path = directory / (name + ".npz")
    assert not path.exists()
    np.savez_compressed(path, **{key: np.asarray(value) for key, value in values.items()})
    return ref(path)


def profile_rows(value):
    return np.asarray(value)[:, :60].reshape(-1)


save()
try:
    ocean = ResearchOcean(config, CASES["calibration_trajectory"])
    settings = dict(ocean.sim.state.settings.items())
    report["settings"] = settings
    report["prepared_time_seconds"] = float(ocean.initial.variables.time)
    check("prescribed positive mixing configuration",
          not any(settings[name] for name in ("enable_tke", "enable_eke", "enable_idemix"))
          and settings["kappaH_0"] > 0 and settings["K_iso_0"] > 0, settings["kappaH_0"])
    report["prepared_state"] = arrays("prepared", **dict(ocean.initial.variables.items()))
    response = Response(ocean, jnp.array([8, 9, 4]), config)
    provider = response.finite_provider()
    point = jnp.zeros(3)
    depth = np.asarray(ocean.initial.variables.zt)
    times = np.array([120., 240., 360.])
    correlation = np.kron(np.exp(-np.abs(times[:, None] - times) / 120.),
                          np.kron(np.eye(4), np.exp(-np.abs(depth[:, None] - depth) / 400.)))
    chol = np.linalg.cholesky(correlation)
    seed_profile = np.cos(np.arange(180) + 0.5)
    seed_profile /= np.linalg.norm(seed_profile)
    seed = np.zeros((3, 64))
    seed[:, :60] = seed_profile.reshape(3, 60)
    report["stage"] = "annual_adjoint"
    save()
    adjoint = np.asarray(provider.vjp(point, jnp.asarray(seed)))
    report["checkpoint_statistics"] = provider.statistics
    check("device checkpoints and reverse-only compiler option",
          len(provider.statistics) == 3 and all(
              item["ram_storage_platform"] == "gpu"
              and item["reverse_compiler_options"] == {"xla_backend_optimization_level": 0}
              for item in provider.statistics), len(provider.statistics))
    memory("annual_adjoint")
    report["stage"] = "complete_annual_jacobian"
    save()
    values, columns = provider.jacobian(point)
    values, columns = np.asarray(values), np.asarray(columns)
    check("finite complete response Jacobian", columns.shape == (3, 3, 64)
          and np.isfinite(columns).all() and np.isfinite(values).all(), list(columns.shape))
    dense_gradient = np.einsum("cto,to->c", columns, seed)
    check("annual JVP/VJP", np.allclose(adjoint, dense_gradient, rtol=1e-5, atol=1e-9),
          dict(adjoint=adjoint.tolist(), complete_Jacobian_pullback=dense_gradient.tolist()))
    report["linearization"] = arrays("linearization", values=values, columns=columns,
                                      adjoint=adjoint, seed=seed, depths=depth,
                                      correlation=correlation, cholesky=chol)
    memory("complete_annual_jacobian")
    ordinary = np.asarray(provider.values(point))
    check("ordinary/tangent primal", np.allclose(ordinary, values, rtol=1e-10, atol=1e-9),
          float(np.max(np.abs(ordinary - values))))
    whiten = lambda value: solve_triangular(chol, profile_rows(value), lower=True)
    report["stage"] = "ordinary_annual_differences"
    save()
    for control in range(3):
        target = whiten(columns[control])
        consecutive = 0
        for epsilon in spec["numerical_criteria"]["FD_scales"]:
            delta = np.eye(3)[control] * epsilon
            plus, minus = np.asarray(provider.values(jnp.asarray(delta))), np.asarray(provider.values(jnp.asarray(-delta)))
            difference = whiten((plus - minus) / (2 * epsilon))
            errors = np.linalg.norm((difference - target).reshape(12, 15), axis=1)
            norms = np.linalg.norm(target.reshape(12, 15), axis=1)
            passes = errors <= 1e-8 + 2e-3 * norms
            item = dict(control=control, epsilon=epsilon, groups_passed=int(passes.sum()),
                        group_errors=errors.tolist(), group_derivative_norms=norms.tolist(),
                        all_profile_groups_pass=bool(passes.all()),
                        arrays=arrays(f"FD-{control}-{epsilon}", plus=plus, minus=minus))
            report["derivative_samples"].append(item)
            consecutive = consecutive + 1 if passes.all() else 0
            save()
            if consecutive == 2:
                break
        check(f"control {control} complete profile Jacobian at two adjacent scales",
              consecutive == 2, [row["groups_passed"] for row in report["derivative_samples"] if row["control"] == control])
    report["stage"] = "declared_uncertainty_scale"
    save()
    for control, amplitude in enumerate(spec["inference"]["prior_standard_deviations"]):
        for sign in (-1, 1):
            delta = np.eye(3)[control] * amplitude * sign
            changed = np.asarray(provider.values(jnp.asarray(delta)))
            achieved = whiten(changed - ordinary)
            predicted = whiten(np.einsum("c,cto->to", delta, columns))
            error = float(np.linalg.norm(achieved - predicted) / np.sqrt(180))
            report["finite_changes"].append(dict(
                controls=delta.tolist(), whitened_RMS_achieved=float(np.linalg.norm(achieved) / np.sqrt(180)),
                whitened_RMS_prediction_error=error,
                linear_adequacy_screen_passes=error <= spec["numerical_criteria"]["linear_RMS_error_in_noise_units"],
                arrays=arrays(f"prior-{control}-{sign}", controls=delta, values=changed),
            ))
            save()
    truth = np.asarray(spec["inference"]["truth"])
    truth_values = np.asarray(provider.values(jnp.asarray(truth)))
    report["truth_response"] = arrays("truth", controls=truth, values=truth_values)
    memory("complete")
    report.update(status="passed", stage="preflight_complete",
                  decision="Proceed to noisy inference with this explicit prescribed-mixing model. Use full nonlinear trial responses; the recorded prior-scale errors determine whether a local Gaussian summary is adequate.")
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(),
                  decision="Stop inference admission at the failed prerequisite. Preserve all completed products and scales; distinguish a physical, numerical or resource limitation before any new run.")
finally:
    save()
print(json.dumps(dict(status=report["status"], stage=report["stage"], seconds=report["seconds"])), flush=True)
