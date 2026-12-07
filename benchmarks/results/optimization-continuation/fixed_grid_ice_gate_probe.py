"""Test whether the hard ice forcing mask explains finite grid-response jumps."""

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
import zipfile

os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  XLA_PYTHON_CLIENT_MEM_FRACTION="0.80",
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
spec_path = root / "fixed-grid-ice-gate-specification.json"
spec = json.loads(spec_path.read_text())
directory = root / "fixed-grid-ice-gate-probe-gpu"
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


parent = json.loads(checked(spec["parent"]).read_text())
assert parent["status"] == "failed"
assert json.loads(checked(spec["verification"]).read_text())["status"] == "passed"
for name, digest in parent["provenance"]["source_sha256"].items():
    assert ref(name)["sha256"] == digest
parent_spec = json.loads(checked(parent["specification"]).read_text())
reference = json.loads(checked(parent_spec["reference"]).read_text())
one_day = json.loads(checked(reference["parent"]).read_text())
native = json.loads(checked(one_day["parent"]).read_text())
config = dict(parent["config"], artifact_directory=str(directory))
report = dict(status="running", stage="setup", producer=ref(__file__), specification=ref(spec_path),
              parent=spec["parent"], config=config,
              provenance=collect(config, source_directory=directory / "sources"),
              trajectories=[], checks=[], conditional_FD=[], ordinary_calls=0, new_forward_steps=0,
              new_tangent_steps=0, hypothesis_supported=False, physical_change_adopted=False,
              original_grid_admission_passes=False, optimization_performed=False)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def check(name, passed, detail):
    report["checks"].append(dict(name=name, passed=bool(passed), detail=detail))
    save()
    assert passed, name


def host(value):
    temporary = jax.device_put(value, device=jax.devices("gpu")[0], may_alias=False)
    return np.array(np.asarray(temporary), copy=True)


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
    prepared = ocean.sim.prepare_integrator(record_diagnostics=(), checkpoint=True)
    settings = ocean.sim.state.settings
    regions = fixed_grid.regional_areas(base.variables, settings, parent_spec["regions_degrees"])
    edges = jnp.asarray(parent_spec["depth_edges_m"])
    target = jnp.asarray(next(row for row in reference["samples"] if row["day"] == 30)["profiles"])
    scale = jnp.asarray([0.05, 0.02])[:, None, None]
    observe = jax.jit(lambda carry: fixed_grid.observe(carry, regions, edges))
    move = jax.jit(lambda coordinate: prepared.with_vertical_grid(
        base, widths=fixed_grid.vertical_widths(base.variables.dzt, coordinate)))

    def ice(carry):
        vs = carry.variables
        month = (vs.time % (360 * 86400)) / (30 * 86400)
        index = jnp.floor(month).astype("int32")
        fraction = month - index
        monthly = lambda name: (1 - fraction) * getattr(vs, name)[..., index] + fraction * getattr(vs, name)[..., (index + 1) % 12]
        temperature = vs.temp[..., -1, vs.tau]
        heat = (monthly("qnet") + monthly("qnec") * (monthly("sst_clim") - temperature)) * vs.maskT[..., -1]
        return (temperature * vs.maskT[..., -1] < -1.8) & (heat < 0)

    ice = jax.jit(ice)

    def cfl(carry):
        vs = carry.variables
        u = jnp.max(abs(vs.u[2:-2, 2:-2, :, vs.tau]) * vs.maskU[2:-2, 2:-2]
                    / (vs.cost[None, 2:-2, None] * vs.dxt[2:-2, None, None]))
        v = jnp.max(abs(vs.v[2:-2, 2:-2, :, vs.tau]) * vs.maskV[2:-2, 2:-2] / vs.dyt[None, 2:-2, None])
        width = vs.dzt * jnp.where(vs.maskT[2:-2, 2:-2], vs.hfacT[2:-2, 2:-2], 1)
        w = jnp.max(abs(vs.w[2:-2, 2:-2, :, vs.tau]) * vs.maskW[2:-2, 2:-2] / width)
        return jnp.stack((jnp.maximum(u, v), w)) * settings.dt_tracer

    cfl = jax.jit(cfl)

    def run(coordinate, label, frozen=None):
        report["ordinary_calls"] += 1
        assert report["ordinary_calls"] <= spec["budget"]["ordinary_calls"]
        carry = move(jnp.asarray(coordinate, dtype=jnp.float64))
        prepared.check_status(carry)
        maximum_cfl = np.zeros(2)
        recorded = {name: [] for name in ("legacy_masks", "used_masks", "temperature", "salinity", "heat_flux", "salt_flux")}
        for step in range(30):
            vs = carry.variables
            legacy = host(ice(carry))
            recorded["legacy_masks"].append(legacy)
            recorded["used_masks"].append(legacy if frozen is None else frozen[step])
            recorded["temperature"].append(host(vs.temp[..., -1, vs.tau]))
            recorded["salinity"].append(host(vs.salt[..., -1, vs.tau]))
            carry, _ = prepared.step(carry)
            prepared.check_status(carry)
            maximum_cfl = np.maximum(maximum_cfl, np.asarray(cfl(carry)))
            assert np.isfinite(maximum_cfl).all() and np.max(maximum_cfl) <= 0.5
            report["new_forward_steps"] += 1
            recorded["heat_flux"].append(host(carry.variables.forc_temp_surface))
            recorded["salt_flux"].append(host(carry.variables.forc_salt_surface))
        profiles = host(observe(carry))
        value = float(jnp.mean(((jnp.asarray(profiles) - target) / scale)**2))
        payload = arrays(label, profiles=profiles, **{key: np.stack(values) for key, values in recorded.items()})
        report["trajectories"].append(dict(coordinate=coordinate, label=label, profiles=profiles.tolist(),
                                            value=value, arrays=payload, frozen_mask=frozen is not None,
                                            maximum_CFL=maximum_cfl.tolist()))
        save()
        return profiles, recorded, carry

    point = spec["coordinate"]
    epsilon = spec["activity_epsilon"]
    report["stage"] = "original_ice_activity"
    save()
    baseline_profiles, baseline, baseline_final = run(point, "original-baseline")
    for coordinate, label in ((point + epsilon, "original-plus"), (point - epsilon, "original-minus")):
        profiles, _, _ = run(coordinate, label)
        expected = next(row for row in parent["evaluations"] if abs(row["coordinate"] - coordinate) < 1e-14)
        check(label + " saved response replay", np.allclose(profiles, expected["profiles"], rtol=1e-10, atol=1e-9),
              float(np.max(abs(profiles - expected["profiles"]))))
    expected = next(row for row in parent["evaluations"] if row.get("label") == "admission-ordinary")
    check("baseline saved response replay", np.allclose(baseline_profiles, expected["profiles"], rtol=1e-10, atol=1e-9),
          float(np.max(abs(baseline_profiles - expected["profiles"]))))
    masks = np.stack(baseline["used_masks"])
    differences = []
    for row in report["trajectories"][1:]:
        with np.load(checked(row["arrays"])) as archive:
            changed = archive["used_masks"] != masks
        per_step = changed[:, 2:-2, 2:-2].sum(axis=(1, 2))
        differences.append(dict(label=row["label"], changed_interior_cell_steps=int(per_step.sum()),
                                first_changed_day=None if not per_step.any() else int(np.flatnonzero(per_step)[0]),
                                per_step=per_step.tolist()))
    report["original_mask_differences"] = differences
    if not any(row["changed_interior_cell_steps"] for row in differences):
        report.update(status="measured", stage="complete", ice_activity_hypothesis_excluded=True,
                      decision="The tested trajectories have identical ice masks. Do not run the frozen-mask ablation; investigate another mechanism.")
    else:
        report["stage"] = "frozen_mask_ablation"
        save()
        module = importlib.import_module("veros.setups.global_4deg.global_4deg")
        original_path = Path(module.__file__)
        tree = ast.parse(original_path.read_text())
        original = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "set_forcing_kernel")
        modified = copy.deepcopy(original)
        assignments = [node for node in ast.walk(modified) if isinstance(node, ast.Assign)
                       and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "mask"]
        assert len(assignments) == 1
        old_expression = copy.deepcopy(assignments[0].value)
        assignments[0].value = ast.parse("baseline_ice_masks[vs.itt]", mode="eval").body
        override = directory / "frozen_ice_forcing_kernel.py"
        override.write_text(ast.unparse(ast.fix_missing_locations(ast.Module(body=[modified], type_ignores=[]))) + "\n")
        # Check the exact single-expression change before executing the controlled model.
        restored = copy.deepcopy(modified)
        node = next(node for node in ast.walk(restored) if isinstance(node, ast.Assign)
                    and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "mask")
        node.value = old_expression
        assert ast.dump(original) == ast.dump(restored)
        mask_file = arrays("baseline-prescribed-ice", masks=masks)
        namespace = dict(vars(module), baseline_ice_masks=jnp.asarray(masks))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[modified], type_ignores=[])), str(override), "exec"), namespace)
        module.set_forcing_kernel = namespace["set_forcing_kernel"]
        report["runtime_override"] = dict(original_source=ref(original_path), override=ref(override), masks=mask_file,
                                            only_changed_assignment="mask = baseline_ice_masks[vs.itt]",
                                            physical_model_changed_for_diagnostic=True)
        jax.clear_caches()
        gc.collect()
        prepared = ocean.sim.prepare_integrator(record_diagnostics=(), checkpoint=True)
        move = jax.jit(lambda coordinate: prepared.with_vertical_grid(
            base, widths=fixed_grid.vertical_widths(base.variables.dzt, coordinate)))
        fixed_profiles, _, fixed_final = run(point, "frozen-baseline", masks)
        check("frozen-mask baseline profile replay", np.allclose(fixed_profiles, baseline_profiles, rtol=1e-10, atol=1e-9),
              float(np.max(abs(fixed_profiles - baseline_profiles))))
        replay = []
        for name, value in baseline_final.variables.items():
            a, b = host(value), host(getattr(fixed_final.variables, name))
            valid = np.allclose(a, b, rtol=1e-10, atol=1e-9) if np.issubdtype(a.dtype, np.floating) else np.array_equal(a, b)
            replay.append(dict(field=name, passed=bool(valid), bitwise=bool(np.array_equal(a, b))))
        check("frozen-mask baseline native replay", all(row["passed"] for row in replay), replay)
        initial, direction = jax.jvp(move, (jnp.asarray(point),), (jnp.asarray(1.),))
        carry = initial
        tangent_step = jax.jit(lambda carry, tangent: jax.jvp(lambda c: prepared.step(c)[0], (carry,), (tangent,)))
        for _ in range(30):
            _, direction = tangent_step(carry, direction)
            carry, _ = prepared.step(carry)
            prepared.check_status(carry)
            report["new_tangent_steps"] += 1
        _, profile_tangent = jax.jvp(observe, (carry,), (direction,))
        original_tangent = np.asarray(parent["derivative_audits"][0]["profile_tangent"])
        check("conditional baseline tangent unchanged", np.allclose(profile_tangent, original_tangent, rtol=1e-5, atol=1e-9),
              dict(maximum_difference=float(np.max(abs(profile_tangent - original_tangent)))))
        consecutive = 0
        for epsilon in spec["conditional_FD_scales"]:
            plus, _, _ = run(point + epsilon, f"frozen-plus-{epsilon}", masks)
            minus, _, _ = run(point - epsilon, f"frozen-minus-{epsilon}", masks)
            difference = (plus - minus) / (2 * epsilon)
            errors = np.linalg.norm((difference - profile_tangent) / scale, axis=2)
            norms = np.linalg.norm(profile_tangent / scale, axis=2)
            passes = np.asarray(errors <= 1e-8 + 2e-3 * norms)
            loss = lambda profiles: float(np.mean(((profiles - np.asarray(target)) / np.asarray(scale))**2))
            scalar_difference = (loss(plus) - loss(minus)) / (2 * epsilon)
            scalar_tangent = float(np.mean(2 * (fixed_profiles - np.asarray(target)) * np.asarray(profile_tangent) / np.asarray(scale)**2))
            scalar_pass = bool(np.isclose(scalar_difference, scalar_tangent, rtol=2e-3, atol=1e-8))
            report["conditional_FD"].append(dict(epsilon=epsilon, groups_pass=passes.tolist(),
                group_errors=np.asarray(errors).tolist(), group_norms=np.asarray(norms).tolist(),
                scalar_FD=scalar_difference, scalar_JVP=scalar_tangent, scalar_pass=scalar_pass))
            consecutive = consecutive + 1 if passes.all() and scalar_pass else 0
            save()
        report.update(status="measured", stage="complete", hypothesis_supported=consecutive >= 2,
                      decision="Retain the original failed grid admission. The controlled baseline-mask model diagnoses a feedback mechanism only; do not adopt it as an ice/ocean physical formulation or optimize it as the original model.")
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
finally:
    report["device_memory"] = jax.devices("gpu")[0].memory_stats()
    save()
print(json.dumps(dict(status=report["status"], stage=report["stage"], hypothesis_supported=report["hypothesis_supported"], seconds=report["seconds"])), flush=True)
