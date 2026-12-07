"""Distinguish annual infinitesimal derivatives from prior-scale nonlinearity."""

import hashlib
import json
import os
from pathlib import Path
import time
import traceback

os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  XLA_PYTHON_CLIENT_MEM_FRACTION="0.80",
                  XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_triangular
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response

root = Path(__file__).resolve().parent
parent_path = root / "noisy-annual-fixed-preflight-gpu/result.json"
parent = json.loads(parent_path.read_text())
assert parent["status"] == "failed"
spec_path = root / "noisy-annual-scale-probe-specification.json"
spec = json.loads(spec_path.read_text())
directory = root / "noisy-annual-fixed-scale-probe-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"]
    return Path(item["path"])


checked(spec["parent"])
for name, digest in parent["provenance"]["source_sha256"].items():
    assert ref(name)["sha256"] == digest, name
config = dict(parent["config"], artifact_directory=str(directory))
report = dict(status="running", stage="restore", producer=ref(__file__), parent=ref(parent_path),
              specification=ref(spec_path), config=config,
              provenance=collect(config, source_directory=directory / "sources"),
              finite_changes=[], derivative_samples=[], checks=[], forward_calls=0,
              completed_matrix_case=False, noisy_fit_performed=False)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def arrays(name, **values):
    path = directory / (name + ".npz")
    assert not path.exists()
    np.savez_compressed(path, **values)
    return ref(path)


save()
try:
    ocean = ResearchOcean(dict(config, spinup_steps=0), CASES["calibration_trajectory"])
    with np.load(checked(parent["prepared_state"])) as archive:
        for name in ("maskT", "area_t", "dzt", "dzw", "zt"):
            assert np.array_equal(np.asarray(getattr(ocean.initial.variables, name)), archive[name])
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in archive.files})
    ocean.prepared.check_status(ocean.initial)
    assert float(ocean.initial.variables.time) == parent["prepared_time_seconds"]
    provider = Response(ocean, jnp.array([8, 9, 4]), config).finite_provider()
    with np.load(checked(parent["linearization"])) as archive:
        baseline, columns, chol = archive["values"], archive["columns"], archive["cholesky"]

    def values(point):
        report["forward_calls"] += 1
        assert report["forward_calls"] <= spec["budget"]["maximum_forward_calls"]
        result = np.asarray(provider.values(jnp.asarray(point, dtype=float)))
        assert np.isfinite(result).all()
        return result

    def whiten(value):
        return solve_triangular(chol, np.asarray(value)[:, :60].reshape(-1), lower=True)

    ordinary = values(np.zeros(3))
    assert np.array_equal(ordinary, baseline), "restored annual ordinary response must replay bitwise"
    report["stage"] = "unchanged_prior_scale"
    save()
    for control, amplitude in enumerate(spec["prior_standard_deviations"]):
        for sign in (-1, 1):
            delta = np.eye(3)[control] * amplitude * sign
            changed = values(delta)
            achieved = whiten(changed - baseline)
            predicted = whiten(np.einsum("c,cto->to", delta, columns))
            error = float(np.linalg.norm(achieved - predicted) / np.sqrt(180))
            report["finite_changes"].append(dict(
                controls=delta.tolist(), whitened_RMS_achieved=float(np.linalg.norm(achieved) / np.sqrt(180)),
                whitened_RMS_prediction_error=error, linear_adequacy_screen_passes=error <= 0.25,
                arrays=arrays(f"prior-{control}-{sign}", values=changed, controls=delta)))
            save()
    report["stage"] = "finer_derivative_scales"
    save()
    for control in range(3):
        target = whiten(columns[control])
        consecutive = 0
        previous_remainder, previous_scale = None, None
        for epsilon in spec["FD_scales"]:
            delta = np.eye(3)[control] * epsilon
            plus, minus = values(delta), values(-delta)
            central = whiten((plus - minus) / (2 * epsilon))
            errors = np.linalg.norm((central - target).reshape(12, 15), axis=1)
            norms = np.linalg.norm(target.reshape(12, 15), axis=1)
            passes = errors <= 1e-8 + 2e-3 * norms
            remainder = float(max(np.linalg.norm(whiten(plus - baseline) - epsilon * target),
                                  np.linalg.norm(whiten(minus - baseline) + epsilon * target)))
            order = None if previous_remainder is None or min(remainder, previous_remainder) <= 1e-10 else float(
                np.log(previous_remainder / remainder) / np.log(previous_scale / epsilon))
            report["derivative_samples"].append(dict(
                control=control, epsilon=epsilon, groups_passed=int(passes.sum()),
                group_errors=errors.tolist(), group_norms=norms.tolist(),
                all_profile_groups_pass=bool(passes.all()), remainder_norm=remainder, previous_scale_order=order,
                arrays=arrays(f"FD-{control}-{epsilon}", plus=plus, minus=minus)))
            consecutive = consecutive + 1 if passes.all() else 0
            resolved = (order is not None and order >= 1.7) or (
                previous_remainder is not None and max(remainder, previous_remainder) <= 1e-10)
            previous_remainder, previous_scale = remainder, epsilon
            save()
            if consecutive >= 2 and resolved:
                break
        passed = consecutive >= 2 and resolved
        report["checks"].append(dict(control=control, two_adjacent_profile_matches_and_Taylor=bool(passed)))
        save()
        assert passed, f"control {control} finer derivative gate"
    truth = np.asarray(spec["truth"])
    report["truth_response"] = arrays("truth", controls=truth, values=values(truth))
    report.update(status="passed", stage="complete", numerical_inference_admission=True,
                  linear_prior_adequacy=all(row["linear_adequacy_screen_passes"] for row in report["finite_changes"]),
                  scope="New finer-scale numerical admission with unchanged physical model, observational errors and prior amplitudes. The original finite-scale failure remains failed. Full nonlinear trial and fitted-point checks remain mandatory before any inference claim.")
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(),
                  numerical_inference_admission=False)
finally:
    save()
print(json.dumps(dict(status=report["status"], stage=report["stage"], seconds=report["seconds"])), flush=True)
