"""Verify and fit the fixed-domain thirty-day coarse-grid comparison."""

import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  XLA_PYTHON_CLIENT_MEM_FRACTION="0.80",
                  XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize_scalar
from benchmarks.ad_demos import fixed_grid
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros.checkpointing import BinomialSchedule, CheckpointedIntegrator

root = Path(__file__).resolve().parent
spec_path = root / "fixed-grid-thirty-day-study-specification.json"
spec = json.loads(spec_path.read_text())
directory = root / "fixed-grid-thirty-day-study-gpu"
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


reference = json.loads(checked(spec["reference"]).read_text())
assert reference["status"] == "passed"
assert json.loads(checked(spec["reference_verification"]).read_text())["status"] == "passed"
one_day = json.loads(checked(reference["parent"]).read_text())
native = json.loads(checked(one_day["parent"]).read_text())
for name, digest in reference["provenance"]["source_sha256"].items():
    assert ref(name)["sha256"] == digest, name
config = dict(reference["config"], artifact_directory=str(directory), checkpoint_storage="device",
              reverse_backend_optimization_level=0)
report = dict(status="running", stage="setup", producer=ref(__file__), specification=ref(spec_path),
              config=config, provenance=collect(config, source_directory=directory / "sources"),
              checks=[], evaluations=[], derivative_audits=[], memory=[], ordinary_response_calls=0,
              ordinary_coarse_steps=0, tangent_steps=0, completed_study=False, completed_matrix_case=False)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def check(name, passed, detail):
    report["checks"].append(dict(name=name, passed=bool(passed), detail=detail))
    save()
    assert passed, name


def host(value):
    return np.asarray(jax.device_put(value, device=jax.devices("gpu")[0], may_alias=False))


def snapshot(name, carry):
    path = directory / (name + ".npz")
    assert not path.exists()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for key, value in carry.variables.items():
            if value.dtype == jax.dtypes.float0:
                continue
            with archive.open(key + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, host(value), allow_pickle=False)
    return ref(path)


def arrays(name, **values):
    path = directory / (name + ".npz")
    assert not path.exists()
    np.savez_compressed(path, **values)
    return ref(path)


def memory(stage):
    statistics = jax.devices("gpu")[0].memory_stats()
    report["memory"].append(dict(stage=stage, device=statistics))
    save()
    assert statistics["peak_bytes_in_use"] <= spec["budget"]["maximum_active_GPU_bytes"]


save()
try:
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    with np.load(checked(native["reference_state"])) as archive:
        assert set(archive.files) == set(ocean.initial.variables.fields())
        base = ocean.prepared.replace_variables(ocean.initial, **{name: jnp.asarray(archive[name]) for name in archive.files})
    fixed_grid.fixed_salinity_conductance(ocean.sim, float(base.variables.dzt[-1]))
    prepared = ocean.sim.prepare_integrator(record_diagnostics=(), checkpoint=True)
    settings = ocean.sim.state.settings
    report["settings"] = dict(settings.items())
    regions = fixed_grid.regional_areas(base.variables, settings, spec["regions_degrees"])
    edges = jnp.asarray(spec["depth_edges_m"])
    target = jnp.asarray(next(row for row in reference["samples"] if row["day"] == 30)["profiles"])
    scale = jnp.asarray([0.05, 0.02])[:, None, None]
    observe = jax.jit(lambda carry: fixed_grid.observe(carry, regions, edges))
    terminal = lambda carry: jnp.mean(((observe(carry) - target) / scale)**2)
    move = jax.jit(lambda coordinate: prepared.with_vertical_grid(
        base, widths=fixed_grid.vertical_widths(base.variables.dzt, coordinate)))

    def cfl(carry):
        vs = carry.variables
        u = jnp.max(abs(vs.u[2:-2, 2:-2, :, vs.tau]) * vs.maskU[2:-2, 2:-2]
                    / (vs.cost[None, 2:-2, None] * vs.dxt[2:-2, None, None]))
        v = jnp.max(abs(vs.v[2:-2, 2:-2, :, vs.tau]) * vs.maskV[2:-2, 2:-2] / vs.dyt[None, 2:-2, None])
        width = vs.dzt * jnp.where(vs.maskT[2:-2, 2:-2], vs.hfacT[2:-2, 2:-2], 1)
        w = jnp.max(abs(vs.w[2:-2, 2:-2, :, vs.tau]) * vs.maskW[2:-2, 2:-2] / width)
        return jnp.stack((jnp.maximum(u, v), w)) * settings.dt_tracer

    cfl = jax.jit(cfl)
    driver = CheckpointedIntegrator(prepared, terminal_objective=terminal,
                                    reverse_compiler_options={"xla_backend_optimization_level": 0})
    tangent_step = jax.jit(lambda carry, tangent: jax.jvp(lambda c: prepared.step(c)[0], (carry,), (tangent,)))

    def monitor(carry):
        numbers = np.asarray(cfl(carry))
        assert np.isfinite(numbers).all() and np.max(numbers) <= spec["maximum_CFL"], numbers
        return numbers

    def ordinary(coordinate, name=None):
        report["ordinary_response_calls"] += 1
        assert report["ordinary_response_calls"] <= spec["budget"]["maximum_ordinary_response_calls"]
        carry = move(jnp.asarray(coordinate, dtype=jnp.float64))
        prepared.check_status(carry)
        maximum = np.zeros(2)
        for _ in range(30):
            carry, _ = prepared.step(carry)
            report["ordinary_coarse_steps"] += 1
            prepared.check_status(carry)
            maximum = np.maximum(maximum, monitor(carry))
        value, profiles = float(terminal(carry)), np.asarray(observe(carry))
        assert np.isfinite(value) and np.isfinite(profiles).all()
        entry = dict(coordinate=float(coordinate), value=value, profiles=profiles.tolist(),
                     maximum_CFL=maximum.tolist())
        if name:
            entry["state"] = snapshot(name, carry)
            entry["label"] = name
        report["evaluations"].append(entry)
        save()
        return value, profiles

    def audit(coordinate, label):
        initial, direction = jax.jvp(move, (jnp.asarray(coordinate),), (jnp.asarray(1.),))
        carry = initial
        maximum = np.zeros(2)
        for _ in range(30):
            _, direction = tangent_step(carry, direction)
            carry, _ = prepared.step(carry)
            report["tangent_steps"] += 1
            prepared.check_status(carry)
            maximum = np.maximum(maximum, monitor(carry))
        tangent_value, tangent = jax.jvp(terminal, (carry,), (direction,))
        _, profile_tangent = jax.jvp(observe, (carry,), (direction,))
        row = dict(coordinate=coordinate, label=label, JVP=float(tangent), tangent_value=float(tangent_value),
                   profile_tangent=np.asarray(profile_tangent).tolist(), maximum_CFL=maximum.tolist(),
                   tangent_state=snapshot(label + "-tangent", carry), FD=[])
        report["derivative_audits"].append(row)
        save()
        result = driver.value_and_grad(
            initial, n_steps=30, schedule=BinomialSchedule(30, ram_checkpoints=16),
            checkpoint_device=jax.devices("gpu")[0], observer=lambda index, state: monitor(state))
        _, pullback = jax.vjp(move, jnp.asarray(coordinate))
        gradient = pullback(result.gradient)[0]
        row.update(VJP=float(gradient), checkpoint_value=float(result.value), checkpoint_statistics=result.statistics,
                   checkpoint_state=snapshot(label + "-checkpoint", result.final),
                   carry_gradient=snapshot(label + "-carry-gradient", result.gradient))
        replay = []
        for name, value in carry.variables.items():
            a, b = host(value), host(getattr(result.final.variables, name))
            equal = np.array_equal(a, b)
            valid = np.allclose(a, b, rtol=1e-10, atol=1e-9) if np.issubdtype(a.dtype, np.floating) else equal
            replay.append(dict(field=name, passed=bool(valid), bitwise=equal))
        row["native_endpoint_replay"] = replay
        check(label + " native transpose", np.isclose(tangent, gradient, rtol=1e-5, atol=1e-9),
              dict(JVP=float(tangent), VJP=float(gradient)))
        check(label + " native endpoint replay", all(item["passed"] for item in replay),
              dict(fields=len(replay), bitwise=sum(item["bitwise"] for item in replay)))
        value, profiles = ordinary(coordinate, label + "-ordinary")
        check(label + " objective primal", np.allclose([value, float(result.value)], float(tangent_value),
                                                        rtol=1e-10, atol=1e-9), value)
        consecutive = 0
        for epsilon in spec["FD_scales"]:
            plus, plus_profiles = ordinary(coordinate + epsilon)
            minus, minus_profiles = ordinary(coordinate - epsilon)
            difference = (plus - minus) / (2 * epsilon)
            errors = np.linalg.norm(((plus_profiles - minus_profiles) / (2 * epsilon) - profile_tangent) / scale, axis=2)
            norms = np.linalg.norm(profile_tangent / scale, axis=2)
            objective_passes = bool(np.isclose(difference, tangent, rtol=2e-3, atol=1e-8))
            groups_pass = np.asarray(errors <= 1e-8 + 2e-3 * norms)
            row["FD"].append(dict(epsilon=epsilon, difference=difference, objective_passes=objective_passes,
                                  groups_pass=groups_pass.tolist(), group_errors=np.asarray(errors).tolist(),
                                  group_norms=np.asarray(norms).tolist(),
                                  arrays=arrays(f"{label}-FD-{epsilon}", plus=plus_profiles, minus=minus_profiles)))
            consecutive = consecutive + 1 if objective_passes and groups_pass.all() else 0
            save()
        check(label + " full profile and objective differences", consecutive >= 2, row["FD"])
        memory(label)
        return value, float(tangent)

    report["stage"] = "baseline"
    save()
    baseline, _ = ordinary(0., "baseline")
    report["baseline_value"] = baseline
    report["stage"] = "thirty_day_derivative_gate"
    save()
    value, tangent = audit(spec["audit_coordinate"], "admission")
    report["stage"] = "useful_finite_changes"
    save()
    for coordinate in spec["bounds"]:
        changed, _ = ordinary(coordinate)
        report.setdefault("finite_changes", []).append(dict(coordinate=coordinate, achieved=changed,
            linear_prediction=value + tangent * (coordinate - spec["audit_coordinate"])))
        save()
    report["stage"] = "bounded_grid_fit"
    save()
    optimization = minimize_scalar(lambda point: ordinary(float(point))[0], bounds=tuple(spec["bounds"]),
                                   method="bounded", options=dict(xatol=1e-3, maxiter=spec["budget"]["optimizer_evaluations"]))
    report["optimizer"] = dict(success=bool(optimization.success), coordinate=float(optimization.x),
                                value=float(optimization.fun), calls=int(optimization.nfev), message=str(optimization.message))
    check("bounded scalar search completes", bool(optimization.success), report["optimizer"])
    candidates = [row for row in report["evaluations"] if spec["bounds"][0] <= row["coordinate"] <= spec["bounds"][1]]
    selected = min(candidates, key=lambda row: row["value"])
    fit = selected["coordinate"]
    report["stage"] = "fitted_point_validation"
    save()
    fitted_value, fitted_gradient = audit(fit, "fitted")
    improvement = 1 - fitted_value / baseline
    report["scientific_outcome"] = dict(coordinate=fit, baseline=baseline, fitted=fitted_value,
                                         relative_improvement=improvement, gradient=fitted_gradient,
                                         five_percent_target_passes=improvement >= 0.05,
                                         global_optimality_established=False)
    report.update(status="measured", stage="complete", completed_study=True,
                  scope="Complete thirty-day fixed-domain prescribed-mixing comparison against a frozen independent 2x refined trajectory. Numerical admission and fitted-point native products and full-profile ordinary checks precede the scientific result. The one-dimensional finite candidate result is relative to this reference; no continuum convergence or original matrix-cell completion is claimed.")
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(),
                  decision="Stop the scientific program at the failed prerequisite and preserve all completed measurements. No unchanged optimization or criterion changes.")
finally:
    save()
print(json.dumps(dict(status=report["status"], stage=report["stage"], seconds=report["seconds"])), flush=True)
