"""Test the grid response with a prescribed baseline convective schedule."""

import ast
import copy
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import time
import traceback

os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
    XLA_PYTHON_CLIENT_MEM_FRACTION="0.65",
    XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos import fixed_grid
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean

root = Path(__file__).resolve().parent
spec_path = root / "fixed-grid-convection-ablation-specification.json"
spec = json.loads(spec_path.read_text())
directory = root / "fixed-grid-convection-ablation-gpu"
directory.mkdir(exist_ok=False)
output = directory / "result.json"
started = time.perf_counter()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


activity = json.loads(checked(spec["activity"]).read_text())
assert activity["status"] == "measured" and not activity["convective_activity_identical"]
assert json.loads(checked(spec["activity_verification"]).read_text())["status"] == "passed"
parent = json.loads(checked(activity["parent"]).read_text())
assert parent["status"] == "failed"
for name, digest in parent["provenance"]["source_sha256"].items():
    assert ref(name)["sha256"] == digest, name
parent_spec = json.loads(checked(parent["specification"]).read_text())
reference = json.loads(checked(parent_spec["reference"]).read_text())
one_day = json.loads(checked(reference["parent"]).read_text())
native = json.loads(checked(one_day["parent"]).read_text())
config = dict(parent["config"], artifact_directory=str(directory))
report = dict(status="running", stage="setup", producer=ref(__file__), specification=ref(spec_path),
    activity=spec["activity"], parent=activity["parent"], config=config,
    provenance=collect(config, source_directory=directory / "sources"), checks=[], trajectories=[], FD=[],
    ordinary_calls=0, new_forward_steps=0, new_tangent_steps=0, adjoint_calls=0,
    physical_change_adopted=False, original_grid_admission_passes=False, optimized=False)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def check(name, condition, detail):
    report["checks"].append(dict(name=name, passed=bool(condition), detail=detail))
    save()
    assert condition, name


def host(value):
    return np.array(np.asarray(jax.device_put(value, device=jax.devices("gpu")[0], may_alias=False)), copy=True)


def arrays(name, **values):
    path = directory / (name + ".npz")
    assert not path.exists()
    np.savez_compressed(path, **values)
    return ref(path)


save()
try:
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    with np.load(checked(native["reference_state"])) as archive:
        base = ocean.prepared.replace_variables(ocean.initial, **{name: jnp.asarray(archive[name]) for name in archive.files})
    fixed_grid.fixed_salinity_conductance(ocean.sim, float(base.variables.dzt[-1]))
    settings = ocean.sim.state.settings
    baseline_row = next(row for row in activity["trajectories"] if row["label"] == "baseline")
    with np.load(checked(baseline_row["arrays"])) as archive:
        # Reconstruct the full original predicate, including inactive and dry entries.
        frozen = archive["Nsqr"] < 0
        times, slots = archive["pre_step_time"], archive["pre_step_tau"]
    initial_iteration, initial_time = int(base.variables.itt), float(base.variables.time)
    check("mask schedule initial clock and iteration", initial_iteration == 0 and initial_time == 0
          and np.array_equal(times, initial_time + np.arange(30) * settings.dt_tracer),
          dict(initial_iteration=initial_iteration, initial_time=initial_time, saved_times=times.tolist()))
    check("recorded input slots", np.array_equal(slots, [1, 2, 0] * 10), slots.tolist())
    module = importlib.import_module("veros.core.tke")
    tree = ast.parse(Path(module.__file__).read_text())
    original = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "set_tke_diffusivities")
    changed = copy.deepcopy(original)
    predicates = [node for node in ast.walk(changed) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Attribute) and node.func.attr == "where"]
    assert len(predicates) == 1
    predicate = copy.deepcopy(predicates[0].args[0])
    assert ast.dump(predicate) == ast.dump(ast.parse("vs.Nsqr[..., vs.tau] < 0.0", mode="eval").body)
    predicates[0].args[0] = ast.parse("baseline_convective_masks[vs.itt - baseline_initial_iteration]", mode="eval").body
    restored = copy.deepcopy(changed)
    next(node for node in ast.walk(restored) if isinstance(node, ast.Call)
         and isinstance(node.func, ast.Attribute) and node.func.attr == "where").args[0] = predicate
    assert ast.dump(restored) == ast.dump(original)
    override = directory / "prescribed_convection_routine.py"
    override.write_text(ast.unparse(ast.fix_missing_locations(ast.Module(body=[changed], type_ignores=[]))) + "\n")
    mask_ref = arrays("baseline-full-convective-schedule", masks=frozen, pre_step_time=times, pre_step_tau=slots)
    namespace = dict(vars(module), baseline_convective_masks=jnp.asarray(frozen), baseline_initial_iteration=initial_iteration)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[changed], type_ignores=[])), str(override), "exec"), namespace)
    module.set_tke_diffusivities = namespace["set_tke_diffusivities"]
    report["runtime_override"] = dict(original_source=ref(module.__file__), override=ref(override), masks=mask_ref,
        exact_changed_expression="vs.Nsqr[..., vs.tau] < 0.0 replaced by baseline_convective_masks[vs.itt - baseline_initial_iteration]",
        restored_AST_identical=True, physical_model_changed_for_diagnostic=True)
    jax.clear_caches()
    gc.collect()
    prepared = ocean.sim.prepare_integrator(record_diagnostics=(), checkpoint=True)
    regions = fixed_grid.regional_areas(base.variables, settings, parent_spec["regions_degrees"])
    edges = jnp.asarray(parent_spec["depth_edges_m"])
    target = np.asarray(next(row for row in reference["samples"] if row["day"] == 30)["profiles"])
    scale = np.asarray([0.05, 0.02])[:, None, None]
    observe = jax.jit(lambda carry: fixed_grid.observe(carry, regions, edges))
    move = jax.jit(lambda coordinate: prepared.with_vertical_grid(base, widths=fixed_grid.vertical_widths(base.variables.dzt, coordinate)))

    @jax.jit
    def cfl(carry):
        vs = carry.variables
        u = jnp.max(abs(vs.u[2:-2, 2:-2, :, vs.tau]) * vs.maskU[2:-2, 2:-2]
                    / (vs.cost[None, 2:-2, None] * vs.dxt[2:-2, None, None]))
        v = jnp.max(abs(vs.v[2:-2, 2:-2, :, vs.tau]) * vs.maskV[2:-2, 2:-2] / vs.dyt[None, 2:-2, None])
        width = vs.dzt * jnp.where(vs.maskT[2:-2, 2:-2], vs.hfacT[2:-2, 2:-2], 1)
        w = jnp.max(abs(vs.w[2:-2, 2:-2, :, vs.tau]) * vs.maskW[2:-2, 2:-2] / width)
        return jnp.stack((jnp.maximum(u, v), w)) * settings.dt_tracer

    def run(coordinate, label):
        report["ordinary_calls"] += 1
        assert report["ordinary_calls"] <= spec["budget"]["ordinary_calls"]
        carry = move(jnp.asarray(coordinate, dtype=jnp.float64))
        maximum = np.zeros(2)
        for index in range(30):
            assert int(carry.variables.itt) - initial_iteration == index
            carry, _ = prepared.step(carry)
            prepared.check_status(carry)
            report["new_forward_steps"] += 1
            assert report["new_forward_steps"] <= spec["budget"]["maximum_ordinary_steps"]
            maximum = np.maximum(maximum, host(cfl(carry)))
            assert np.isfinite(maximum).all() and np.max(maximum) <= .5
        profiles = host(observe(carry))
        report["trajectories"].append(dict(coordinate=coordinate, label=label, profiles=profiles.tolist(),
            maximum_CFL=maximum.tolist(), value=float(np.mean(((profiles - target) / scale)**2))))
        save()
        return carry, profiles

    point = spec["coordinate"]
    report["stage"] = "conditional_baseline"
    baseline_final, baseline_profiles = run(point, "frozen-baseline")
    original_row = next(row for row in parent["evaluations"] if row.get("label") == "admission-ordinary")
    check("baseline bitwise profiles", np.array_equal(baseline_profiles, original_row["profiles"]), baseline_profiles.tolist())
    replay = []
    with np.load(checked(original_row["state"])) as archive:
        check("baseline full endpoint field set", set(archive.files) == set(baseline_final.variables.fields()),
              dict(saved_count=len(archive.files), current_count=len(baseline_final.variables.fields())))
        for name in archive.files:
            replay.append(dict(field=name, bitwise=bool(np.array_equal(host(getattr(baseline_final.variables, name)), archive[name]))))
    report["native_baseline_replay"] = replay
    check("all native baseline fields bitwise", len(replay) == 121 and all(row["bitwise"] for row in replay), replay)
    report["stage"] = "conditional_baseline_tangent"
    carry, direction = jax.jvp(move, (jnp.asarray(point),), (jnp.asarray(1.),))
    tangent_step = jax.jit(lambda c, dc: jax.jvp(lambda state: prepared.step(state)[0], (c,), (dc,)))
    for _ in range(30):
        _, direction = tangent_step(carry, direction)
        carry, _ = prepared.step(carry)
        report["new_forward_steps"] += 1
        report["new_tangent_steps"] += 1
        prepared.check_status(carry)
        assert report["new_tangent_steps"] <= spec["budget"]["maximum_tangent_steps"]
    tangent_values, tangent = jax.jvp(observe, (carry,), (direction,))
    tangent = host(tangent)
    original_tangent = np.asarray(parent["derivative_audits"][0]["profile_tangent"])
    check("conditional baseline tangent unchanged", np.allclose(tangent, original_tangent, rtol=1e-5, atol=1e-9),
          float(np.max(abs(tangent - original_tangent))))
    check("conditional tangent baseline primal", np.array_equal(host(tangent_values), baseline_profiles), True)
    report["linearization"] = arrays("conditional-linearization", profiles=baseline_profiles, tangent=tangent,
        reference=target, scale=scale, original_tangent=original_tangent)
    report["stage"] = "conditional_FD"
    for epsilon in spec["FD_scales"]:
        _, plus = run(point + epsilon, f"plus-{epsilon}")
        _, minus = run(point - epsilon, f"minus-{epsilon}")
        difference = (plus - minus) / (2 * epsilon)
        errors = np.linalg.norm((difference - tangent) / scale, axis=2)
        norms = np.linalg.norm(tangent / scale, axis=2)
        passes = errors <= 1e-8 + 2e-3 * norms
        scalar_FD = (np.mean(((plus - target) / scale)**2) - np.mean(((minus - target) / scale)**2)) / (2 * epsilon)
        scalar_JVP = float(np.mean(2 * (baseline_profiles - target) * tangent / scale**2))
        scalar_pass = bool(np.isclose(scalar_FD, scalar_JVP, rtol=2e-3, atol=1e-8))
        report["FD"].append(dict(epsilon=epsilon, groups_pass=passes.tolist(), group_errors=errors.tolist(),
            group_norms=norms.tolist(), scalar_FD=float(scalar_FD), scalar_JVP=scalar_JVP, scalar_pass=scalar_pass,
            arrays=arrays(f"FD-{epsilon}", plus=plus, minus=minus)))
        save()
    report.update(status="measured", stage="complete", isolated_convective_schedule_sufficient=
        all(np.asarray(row["groups_pass"]).all() and row["scalar_pass"] for row in report["FD"]),
        decision="Conditional finite-difference outcomes diagnose sufficiency of prescribed baseline convective activity only. This is a separate physical model. Retain original failed gates; do not adopt frozen convection or optimize the original study from this result.")
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
finally:
    report["device_memory"] = jax.devices("gpu")[0].memory_stats()
    save()
print(json.dumps(dict(status=report["status"], stage=report["stage"], seconds=report["seconds"])), flush=True)
