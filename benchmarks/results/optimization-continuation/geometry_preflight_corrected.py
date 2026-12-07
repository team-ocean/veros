"""Measure native reference metrics and closed-basin section observability."""

from pathlib import Path
import hashlib
import json
import time

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import numpy as np
from benchmarks.ad_demos.grid_reference import project_tracer
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.research_ocean import ResearchOcean

root = Path(__file__).parent
output = root / "geometry-preflight-corrected" / "products.json"
assert not output.exists()
output.parent.mkdir(exist_ok=True)
started = time.perf_counter()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


report = dict(
    status="running",
    producer=reference(Path(__file__)),
    sources=[reference(Path(name)) for name in (
        "veros/core/numerics.py", "veros/core/external/solve_pressure.py",
        "veros/core/external/poisson_matrix.py", "benchmarks/ad_demos/grid_reference.py",
        "benchmarks/ad_demos/research_ocean.py", "benchmarks/ad_demos/adjusted_basin.py",
    )],
    new_root_solves=0,
)


def save():
    report["seconds"] = time.perf_counter() - started
    output.write_text(json.dumps(report, indent=2) + "\n")


save()
parent = root / "tke-error-attribution.json"
prior = json.loads(parent.read_text())
snapshot = Path(prior["snapshot"]["path"])
assert reference(snapshot) == prior["snapshot"]
with np.load(snapshot) as data:
    dx, dy = data["dxt"][2:-2], data["dyt"][2:-2]
    lat, area = data["yt"][2:-2], data["area_t"][2:-2, 2:-2]
    cost = data["cost"][2:-2]
np.testing.assert_allclose(area, dx[:, None] * dy * cost, rtol=1e-14)
np.testing.assert_allclose(np.diff(lat), 4, atol=1e-14)
fine_lat = np.stack((lat - 1, lat + 1), axis=1).reshape(-1)
fine_area = np.repeat(dx / 2, 2)[:, None] * np.repeat(dy / 2, 2) * np.cos(np.deg2rad(fine_lat))
summed = fine_area.reshape(len(dx), 2, len(dy), 2).sum(axis=(1, 3))
ratio = summed / area
np.testing.assert_allclose(ratio, np.cos(np.deg2rad(1)), rtol=1e-14)
coarse_thickness = np.ones(area.shape + (1,))
fine_thickness = np.full(fine_area.shape + (2,), .5)
projection = jax.jit(project_tracer)(
    np.ones_like(fine_thickness), fine_thickness, fine_area, coarse_thickness, area
)
np.testing.assert_allclose(projection["values"][..., 0], ratio, rtol=1e-14)
assert float(projection["geometry_residual"]) > 1e-4
assert float(projection["inventory_residual"]) < 1e-14
report["global_metrics"] = dict(
    parent=reference(parent), snapshot=reference(snapshot),
    horizontal_refinement=2, fine_to_coarse_area_ratio=float(np.mean(ratio)),
    maximum_relative_area_mismatch=float(np.max(np.abs(ratio - 1))),
    projection_geometry_residual=float(projection["geometry_residual"]),
    native_inventory_residual=float(projection["inventory_residual"]),
    constant_field_error=float(np.max(np.abs(np.asarray(projection["values"]) - 1))),
    new_ocean_operator_calls=0,
    scope="Native midpoint metric on the saved uniform four-degree grid, with aligned half-width cells. The current projector conserves native inventories but changes a constant field and rejects the geometry. This is a reference measure incompatibility, not evidence against all possible refined-grid reference designs.",
)
save()

config = dict(setup="adjusted_basin", physics="fixed", neutral_policy="nonstable", spinup_steps=0)
ocean = ResearchOcean(config, CASES["geometry_equilibrium"])
carry = ocean.initial
settings = ocean.sim.state.settings
report["basin"] = dict(config=config, settings=dict(settings.items()), steps=[], section=ocean.drake)
save()
for step in range(4):
    old = carry
    carry = ocean.prepared.advance(carry, n_steps=1, final_only=True)[0]
    ocean.prepared.check_status(carry)
    vs, before = carry.variables, old.variables
    q_u = np.asarray(vs.u[..., vs.tau] * vs.dzt * vs.hfacU).sum(axis=2)
    q_v = np.asarray(vs.v[..., vs.tau] * vs.dzt * vs.hfacV).sum(axis=2)
    divergence = (q_u[2:-2, 2:-2] - q_u[1:-3, 2:-2]) / (
        np.asarray(vs.cost)[None, 2:-2] * np.asarray(vs.dxt)[2:-2, None]
    )
    divergence += (
        np.asarray(vs.cosu)[None, 2:-2] * q_v[2:-2, 2:-2]
        - np.asarray(vs.cosu)[None, 1:-3] * q_v[2:-2, 1:-3]
    ) / (np.asarray(vs.cost)[None, 2:-2] * np.asarray(vs.dyt)[None, 2:-2])
    storage = np.asarray(vs.psi[..., vs.tau] - before.psi[..., before.tau])[2:-2, 2:-2]
    storage = storage / (settings.grav * settings.dt_tracer)
    area = np.asarray(vs.area_t)[2:-2, 2:-2]
    west = slice(0, ocean.drake - 1)
    flux = float(np.sum(q_u[ocean.drake, 2:-2] * np.asarray(vs.dyt)[2:-2]))
    observed = float(ocean.observe(carry)[ocean.acc_index] * ocean.observation_scales[ocean.acc_index])
    np.testing.assert_allclose(flux, observed, atol=1e-9, rtol=1e-12)
    integrated_divergence = float(np.sum(divergence[west] * area[west]))
    np.testing.assert_allclose(integrated_divergence, flux, atol=1e-9, rtol=1e-12)
    storage_rate = float(np.sum(storage[west] * area[west]))
    defect = float(np.sum((divergence + storage)[west] * area[west]))
    local_defect_bound = float(np.sum(np.abs(divergence + storage)[west] * area[west]))
    # The first native pressure solve initializes every pressure history slot.
    if step:
        np.testing.assert_allclose(flux, -storage_rate, atol=1e-8, rtol=1e-7)
    report["basin"]["steps"].append(dict(
        step=step + 1, native_time=float(vs.time), section_flux_m3_s=flux,
        west_surface_storage_rate_m3_s=storage_rate, integrated_continuity_defect_m3_s=defect,
        absolute_local_defect_bound_m3_s=local_defect_bound,
        pressure_history_initialized=bool(step == 0),
    ))
    save()
report["basin"]["scope"] = (
    "Four native steps on the declared partial-cell basin before channel controls. "
    "The geometry exchange observable is exactly the signed whole-section flux. "
    "Its discrete sum is minus west-basin free-surface storage plus continuity-solver defect. "
    "At an exact equilibrium, or a complete periodic average with matching storage endpoints, "
    "the physical mean is zero. This does not exclude a transient objective, gross exchange, "
    "or a section with throughflow, and does not certify the missing geometry cases."
)
report.update(status="measured", new_ocean_operator_calls=4)
save()
print(json.dumps(dict(seconds=report["seconds"], global_metrics=report["global_metrics"], basin=report["basin"]["steps"])))
