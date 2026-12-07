"""Freeze an independent refined ocean and verify the one-day grid objective."""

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
from benchmarks.ad_demos import fixed_grid
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.geometry_reference import RefinedGeometry
from benchmarks.ad_demos.grid_reference import horizontal_alignment_residual
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros.checkpointing import BinomialSchedule, CheckpointedIntegrator

root = Path(__file__).resolve().parent
spec_path = root / "fixed-grid-reference-gate-v2-specification.json"
spec = json.loads(spec_path.read_text())
parent_path = root / "fixed-grid-native-preflight-gpu/result.json"
parent = json.loads(parent_path.read_text())
assert parent["status"] == "passed"
directory = root / "fixed-grid-reference-gate-v2-gpu"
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
assert json.loads(checked(spec["native_verification"]).read_text())["status"] == "passed"
for name, digest in parent["provenance"]["source_sha256"].items():
    assert ref(name)["sha256"] == digest, name
config = dict(parent["config"], artifact_directory=str(directory), steps=1)
report = dict(status="running", stage="restore_coarse", producer=ref(__file__),
              parent=ref(parent_path), specification=ref(spec_path), config=config,
              provenance=collect(config, source_directory=directory / "sources"),
              checks=[], FD_samples=[], finite_changes=[], ordinary_coarse_steps=0, fine_steps=0,
              completed_matrix_case=False, completed_30day_study=False)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def check(name, passed, detail):
    report["checks"].append(dict(name=name, passed=bool(passed), detail=detail))
    save()
    assert passed, name


def snapshot(name, carry):
    path = directory / (name + ".npz")
    assert not path.exists()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for key, value in carry.variables.items():
            temporary = jax.device_put(value, device=jax.devices("gpu")[0], may_alias=False)
            with archive.open(key + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asarray(temporary), allow_pickle=False)
            del temporary
    return ref(path)


save()
try:
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    with np.load(checked(parent["reference_state"])) as archive:
        base = ocean.prepared.replace_variables(ocean.initial, **{name: jnp.asarray(archive[name]) for name in archive.files})
    ocean.initial = base
    fixed_grid.fixed_salinity_conductance(ocean.sim, float(base.variables.dzt[-1]))
    prepared = ocean.sim.prepare_integrator(record_diagnostics=(), checkpoint=True)
    ocean.prepared = prepared
    coarse_settings = ocean.sim.state.settings
    edges = jnp.asarray(spec["depth_edges_m"])
    coarse_areas = fixed_grid.regional_areas(base.variables, coarse_settings, spec["regions_degrees"])
    report["stage"] = "independent_reference_initialization"
    save()
    reference = RefinedGeometry(ocean, 2)
    fine_initial = jax.jit(reference.initial)(base)
    reference.prepared.check_status(fine_initial)
    fine_settings = reference.simulation.state.settings
    fine_areas = fixed_grid.regional_areas(fine_initial.variables, fine_settings, spec["regions_degrees"])
    report["fine_settings"] = dict(fine_settings.items())
    alignment = float(horizontal_alignment_residual(
        base.variables, fine_initial.variables, refinement=2, coord_degree=True,
        metres_per_degree=coarse_settings.degtom))
    fine_depth = np.asarray(fine_initial.variables.ht[2:-2, 2:-2]).reshape(90, 2, 40, 2)
    expected_depth = np.asarray(base.variables.ht[2:-2, 2:-2])[:, None, :, None]
    depth_error = float(np.max(abs(fine_depth - expected_depth)))
    summed_area = np.asarray(fine_areas).reshape(2, 90, 2, 40, 2).sum(axis=(2, 4))
    area_error = float(np.max(abs(summed_area - coarse_areas)) / np.max(coarse_areas))
    check("independent reference physical domain", alignment <= 1e-10 and depth_error <= 1e-9
          and area_error <= 1e-12 and abs(float(jnp.sum(fine_initial.variables.dzt) - jnp.sum(base.variables.dzt))) <= 1e-10,
          dict(horizontal_alignment=alignment, maximum_depth_error_m=depth_error, regional_area_relative_error=area_error))
    whole = [(-180., 180., -90., 90.)]
    whole_coarse = fixed_grid.regional_areas(base.variables, coarse_settings, whole)[0]
    whole_fine = fixed_grid.regional_areas(fine_initial.variables, fine_settings, whole)[0]
    budgets = []
    for name in ("temp", "salt", "dtemp", "dsalt", "dHd"):
        before = np.asarray(getattr(base.variables, name)[2:-2, 2:-2])
        after = np.asarray(getattr(fine_initial.variables, name)[2:-2, 2:-2])
        a = np.asarray(whole_coarse[..., None] * base.variables.dzt * base.variables.hfacT[2:-2, 2:-2])
        b = np.asarray(whole_fine[..., None] * fine_initial.variables.dzt * fine_initial.variables.hfacT[2:-2, 2:-2])
        old = np.einsum("ijk,ijkh->h", a.astype(np.longdouble), before.astype(np.longdouble))
        new = np.einsum("ijk,ijkh->h", b.astype(np.longdouble), after.astype(np.longdouble))
        residual = float(np.max(abs(new - old) / np.maximum(abs(old), 1)))
        budgets.append(dict(field=name, relative_error=residual))
    check("reference initial tracer histories", all(row["relative_error"] <= 1e-12 for row in budgets), budgets)
    report["fine_initial"] = snapshot("fine-initial", fine_initial)
    report["stage"] = "fine_one_day"
    save()
    fine_final, _ = reference.prepared.advance(fine_initial, n_steps=2, final_only=True)
    report["fine_steps"] = 2
    reference.prepared.check_status(fine_final)
    target = jax.lax.stop_gradient(fixed_grid.observe(fine_final, fine_areas, edges))
    report["fine_one_day"] = snapshot("fine-one-day", fine_final)
    report["reference_profiles"] = np.asarray(target).tolist()
    report["fine_device_memory"] = jax.devices("gpu")[0].memory_stats()
    save()
    del fine_initial, fine_final
    scales = jnp.asarray([0.05, 0.02])[:, None, None]
    observe = jax.jit(lambda carry: fixed_grid.observe(carry, coarse_areas, edges))
    terminal = lambda carry: jnp.mean(((observe(carry) - target) / scales)**2)
    move = jax.jit(lambda coordinate: prepared.with_vertical_grid(
        base, widths=fixed_grid.vertical_widths(base.variables.dzt, coordinate)))

    def ordinary(coordinate, name=None):
        carry = move(jnp.asarray(coordinate, dtype=jnp.float64))
        prepared.check_status(carry)
        final, _ = prepared.advance(carry, n_steps=1, final_only=True)
        prepared.check_status(final)
        report["ordinary_coarse_steps"] += 1
        if name:
            report[name] = snapshot(name, final)
        return float(terminal(final))

    report["stage"] = "one_day_scientific_objective"
    save()
    point = jnp.asarray(spec["coordinate"], dtype=jnp.float64)
    initial, direction = jax.jvp(move, (point,), (jnp.asarray(1., dtype=jnp.float64),))
    tangent_step = jax.jit(lambda carry, tangent: jax.jvp(lambda c: prepared.step(c)[0], (carry,), (tangent,)))
    _, final_direction = tangent_step(initial, direction)
    final, _ = prepared.step(initial)
    prepared.check_status(final)
    tangent_value, tangent = jax.jvp(terminal, (final,), (final_direction,))
    report["JVP_steps"] = 1
    report["tangent_reference_primal_steps"] = 1
    driver = CheckpointedIntegrator(prepared, terminal_objective=terminal,
                                    reverse_compiler_options={"xla_backend_optimization_level": 0})
    result = driver.value_and_grad(initial, n_steps=1, schedule=BinomialSchedule(1, ram_checkpoints=16),
                                   checkpoint_device=jax.devices("gpu")[0])
    _, pullback = jax.vjp(move, point)
    gradient = pullback(result.gradient)[0]
    report["checkpoint_statistics"] = result.statistics
    report["objective_derivatives"] = dict(value=float(result.value), JVP=float(tangent), VJP=float(gradient))
    check("one-day objective transpose", np.allclose(tangent, gradient, rtol=1e-5, atol=1e-9), report["objective_derivatives"])
    value = ordinary(point, "coarse-one-day")
    check("one-day objective primal", np.allclose(value, result.value, rtol=1e-10, atol=1e-9)
          and np.allclose(value, tangent_value, rtol=1e-10, atol=1e-9), value)
    consecutive = 0
    for epsilon in spec["FD_scales"]:
        plus, minus = ordinary(point + epsilon), ordinary(point - epsilon)
        difference = (plus - minus) / (2 * epsilon)
        passed = bool(np.isclose(difference, tangent, rtol=2e-3, atol=1e-8))
        report["FD_samples"].append(dict(epsilon=epsilon, plus=plus, minus=minus, difference=difference, passed=passed))
        consecutive = consecutive + 1 if passed else 0
        save()
    check("one-day scientific objective ordinary differences", consecutive >= 2, report["FD_samples"])
    for coordinate in (-0.25, 0.25):
        changed = ordinary(coordinate)
        report["finite_changes"].append(dict(coordinate=coordinate, achieved_objective=changed,
                                              linear_prediction=value + float(tangent) * (coordinate - float(point))))
        save()
    report.update(status="passed", stage="complete",
                  scope="Independent frozen 180x80x30 reference on the same physical domain and one-day horizon. Only the 90x40x15 candidate vertical coordinates vary, with fixed salinity restoring conductance. The actual T/S fixed-depth scientific objective passes native checkpoint transpose, primal and ordinary-difference checks. This is a prerequisite to the specified thirty-day grid comparison, not a completed thirty-day study or a continuum-accuracy claim.")
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
finally:
    save()
print(json.dumps(dict(status=report["status"], stage=report["stage"], seconds=report["seconds"])), flush=True)
