"""Check the fixed-domain global grid family and its physical observation map."""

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
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos import fixed_grid
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros.routines import tracing_context

root = Path(__file__).resolve().parent
directory = root / "fixed-grid-native-preflight-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


spec_path = root / "fixed-grid-native-preflight-specification.json"
spec = json.loads(spec_path.read_text())
config = dict(spec["configuration"], artifact_directory=str(directory))
report = dict(status="running", stage="setup", producer=ref(__file__), specification=ref(spec_path),
              config=config, provenance=collect(config, source_directory=directory / "sources"),
              checks=[], candidates=[], FD_samples=[], new_ocean_steps=0, completed_matrix_case=False)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def check(name, passed, detail):
    report["checks"].append(dict(name=name, passed=bool(passed), detail=detail))
    save()
    assert passed, name


def arrays(name, **data):
    path = directory / (name + ".npz")
    assert not path.exists()
    np.savez_compressed(path, **{key: np.asarray(value) for key, value in data.items()})
    return ref(path)


save()
try:
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    base = ocean.initial
    settings = ocean.sim.state.settings
    fixed_grid.fixed_salinity_conductance(ocean.sim, float(base.variables.dzt[-1]))
    prepared = ocean.sim.prepare_integrator(record_diagnostics=(), checkpoint=True)
    ocean.prepared = prepared
    report["settings"] = dict(settings.items())
    report["reference_state"] = arrays("reference-state", **dict(base.variables.items()))
    regions = fixed_grid.regional_areas(base.variables, settings, spec["regions_degrees"])
    edges = jnp.asarray(spec["depth_edges_m"])
    scale = jnp.array([0.05, 0.02])[:, None, None]

    def controlled(coordinate):
        return prepared.with_vertical_grid(base, widths=fixed_grid.vertical_widths(base.variables.dzt, coordinate))

    move = jax.jit(controlled)
    observe = jax.jit(lambda carry: fixed_grid.observe(carry, regions, edges))
    before = base.variables
    baseline_profiles = np.asarray(observe(base))
    report["observation_geometry"] = arrays("observation-geometry", regions=regions, depth_edges=edges,
                                            baseline_profiles=baseline_profiles)

    def forcing(carry):
        vs = carry.variables
        constant = prepared.replace_variables(
            carry, temp=jnp.ones_like(vs.temp) * 10 * vs.maskT[..., None],
            salt=jnp.ones_like(vs.salt) * 34 * vs.maskT[..., None])
        state = prepared._make_state(constant.variables)
        with tracing_context(), state.variables.unlock():
            ocean.sim.set_forcing(state)
        return state.variables.forc_salt_surface

    forcing = jax.jit(forcing)
    reference_flux = np.asarray(forcing(base))
    report["stage"] = "fixed_domain_invariants"
    save()
    for coordinate in spec["coordinates"]:
        current = move(jnp.asarray(coordinate, dtype=jnp.float64))
        prepared.check_status(current)
        vs = current.variables
        depth_error = max(float(jnp.max(jnp.abs(getattr(vs, name) - getattr(before, name))))
                          for name in ("ht", "hu", "hv"))
        topology = all(np.array_equal(np.asarray(getattr(vs, name)), np.asarray(getattr(before, name)))
                       for name in ("kbot", "maskT", "maskU", "maskV"))
        budgets = []
        for name, grid in (("temp", "T"), ("salt", "T"), ("dtemp", "T"), ("dsalt", "T"),
                           ("dHd", "T"), ("u", "U"), ("v", "V"), ("du", "U"), ("dv", "V")):
            area = np.asarray(getattr(before, "area_" + grid.lower())[2:-2, 2:-2])
            old_w = np.asarray((before.dzt * getattr(before, "hfac" + grid))[2:-2, 2:-2])
            new_w = np.asarray((vs.dzt * getattr(vs, "hfac" + grid))[2:-2, 2:-2])
            old = np.sum(np.asarray(getattr(before, name)[2:-2, 2:-2]) * (area[..., None] * old_w)[..., None], axis=(0, 1, 2), dtype=np.longdouble)
            new = np.sum(np.asarray(getattr(vs, name)[2:-2, 2:-2]) * (area[..., None] * new_w)[..., None], axis=(0, 1, 2), dtype=np.longdouble)
            residual = float(np.max(np.abs(new - old) / np.maximum(np.abs(old), 1)))
            budgets.append(dict(field=name, relative_inventory_error=residual))
        constant = prepared.replace_variables(current, temp=jnp.ones_like(vs.temp) * 10 * vs.maskT[..., None],
                                               salt=jnp.ones_like(vs.salt) * 35 * vs.maskT[..., None])
        constant_error = float(np.max(np.abs(np.asarray(observe(constant)) - np.array([10., 35.])[:, None, None])))
        flux = np.asarray(forcing(current))
        flux_error = float(np.max(np.abs(flux - reference_flux)) / max(np.max(np.abs(reference_flux)), 1e-30))
        positive = bool(np.all(np.asarray(vs.dzt) > 0) and np.all(np.asarray(vs.dzw) > 0))
        row = dict(coordinate=coordinate, physical_depth_maximum_error_m=depth_error,
                   topology_unchanged=topology, inventory_errors=budgets, constant_profile_error=constant_error,
                   fixed_conductance_flux_relative_error=flux_error, positive_native_spacings=positive,
                   state=arrays(f"coordinate-{coordinate}", **dict(vs.items())),
                   profiles=np.asarray(observe(current)).tolist())
        report["candidates"].append(row)
        check(f"fixed physical domain and observation at {coordinate}",
              topology and positive and depth_error <= 1e-9 and constant_error <= 1e-10
              and max(item["relative_inventory_error"] for item in budgets) <= 1e-12
              and flux_error <= 1e-12, row)
    report["stage"] = "native_observation_products"
    save()
    seed = jnp.sin(jnp.arange(16).reshape(2, 2, 4) + 0.3)
    target = jnp.asarray(baseline_profiles) + 0.01 * scale * seed

    def functional(coordinate):
        profiles = fixed_grid.observe(controlled(coordinate), regions, edges)
        return jnp.mean(((profiles - target) / scale)**2)

    point = jnp.asarray(spec["product_coordinate"], dtype=jnp.float64)
    ordinary = jax.jit(functional)
    tangent = jax.jit(lambda value: jax.jvp(functional, (value,), (jnp.ones_like(value),)))
    reverse = jax.jit(jax.value_and_grad(functional), compiler_options={"xla_backend_optimization_level": 0})
    value, derivative = tangent(point)
    reverse_value, gradient = reverse(point)
    check("native observation JVP/VJP", np.allclose(derivative, gradient, rtol=1e-5, atol=1e-9),
          dict(tangent=float(derivative), reverse=float(gradient)))
    check("native observation primal", np.allclose(value, reverse_value, rtol=1e-10, atol=1e-9)
          and np.allclose(value, ordinary(point), rtol=1e-10, atol=1e-9), float(value))
    for epsilon in spec["FD_scales"]:
        plus, minus = float(ordinary(point + epsilon)), float(ordinary(point - epsilon))
        difference = (plus - minus) / (2 * epsilon)
        passed = bool(np.isclose(difference, derivative, rtol=2e-3, atol=1e-8))
        report["FD_samples"].append(dict(epsilon=epsilon, plus=plus, minus=minus,
                                          difference=difference, tangent=float(derivative), passed=passed))
        save()
    check("native observation finite differences", all(row["passed"] for row in report["FD_samples"]),
          report["FD_samples"])
    report.update(status="passed", stage="complete", scope="Global fixed-domain coordinate and observation preflight with no ocean steps. Physical depths, topology, history inventories, constant observations and restoring conductance are invariant. Native remap/observation products pass. The manufactured frozen target verifies this observation functional only; an independent refined scientific reference and finite-horizon objective remain separate gates.")
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
finally:
    save()
print(json.dumps(dict(status=report["status"], stage=report["stage"], seconds=report["seconds"])), flush=True)
