"""Compare reduced and full native implicit solves at closed and opened geometry."""

from pathlib import Path
import hashlib
import json
import importlib.util
import sys
import time

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from veros.ocean_response import OceanMap, canonical

root = Path(__file__).resolve().parent
output = root / "native-wet-krylov-current.json"
assert not output.exists()
started = time.perf_counter()
from benchmarks.ad_demos.provenance import collect

report = dict(provenance=collect(dict(setup="adjusted_basin", device="cpu"), source_directory=root / "native-wet-krylov-current-sources"), status="running", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), geometries=[], completed_case=False)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


spec = importlib.util.spec_from_file_location("geometry_fixture", "test/adjusted_geometry_reference_test.py")
fixture = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = fixture
spec.loader.exec_module(fixture)
owner = fixture.owner
ocean = owner()
from veros import veros_routine


class Land(ocean.sim.__class__):
    @veros_routine
    def set_topography(self, state):
        state.variables.kbot = state.variables.kbot.at[2:-2, 2:-2].set(1).at[3, 3].set(0)


simulation = Land(override=ocean.sim.override_settings)
simulation.setup()
ocean.prepared = simulation.prepare_integrator(record_diagnostics=(), checkpoint=True)
ocean.initial = ocean.prepared.pack(simulation.state)
channel = jnp.zeros((4, 4), bool).at[1, 1].set(True)
for dry_cell in (True, False):
    carry = ocean.prepared.with_wet_geometry(ocean.initial, opening_m=0.0 if dry_cell else 500.0, channel=channel)
    ocean.prepared.check_status(carry)
    model = OceanMap(ocean.prepared, {}, lambda c: jnp.asarray([jnp.sum(c.variables.temp * c.variables.maskT[..., None])]), period_steps=4)
    u = model.inputs.pack((canonical(ocean.prepared, carry), {}))
    x = model.initial(u)
    support = []
    for name, indices, _ in model.state.fields:
        field = getattr(carry.variables, name)
        mask = carry.variables.__metadata__[name].get_mask(ocean.prepared._template.settings, carry.variables)
        support.append(np.ones(indices.size, bool) if mask is None else np.broadcast_to(np.asarray(mask).reshape(mask.shape + (1,) * (field.ndim - mask.ndim)), field.shape).reshape(-1)[indices] != 0)
    active = np.concatenate(support)
    omitted = np.flatnonzero(~active)
    row = dict(dry_cell=dry_cell, coordinates=int(x.size), active=int(active.sum()), omitted=int(omitted.size), checked_columns=0)
    report["geometries"].append(row)
    save()

    from veros.adjustment import ImplicitResponse
    np.testing.assert_array_equal(model.active_state_mask(u), active)
    arguments = (model.initial, model.mapping, model.product, model.transpose, model.observations, model.observation_product, model.observation_transpose)
    full = ImplicitResponse(*arguments)
    reduced = ImplicitResponse(*arguments, state_mask=model.active_state_mask)
    row["solves"] = []
    for transpose in (False, True):
        target = 1e-3 * np.sin(np.arange(x.size) + 1)
        operator = full.operator(np.asarray(x), np.asarray(u), transpose)
        rhs = operator @ target
        full_solution, full_residual, full_info = full.linear_solve(np.asarray(x), np.asarray(u), rhs, transpose=transpose)
        solution, residual, info = reduced.linear_solve(np.asarray(x), np.asarray(u), rhs, transpose=transpose)
        assert full_info == info == 0 and max(full_residual, residual) < 1e-5
        np.testing.assert_allclose(solution, full_solution, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(solution, target, rtol=1e-5, atol=1e-8)
        assert reduced.last_linear_solve["krylov_coordinates"] == int(active.sum())
        row["solves"].append(dict(transpose=transpose, full_residual=full_residual, reduced_residual=residual, solution_maximum_difference=float(np.max(abs(solution-full_solution))), diagnostics=reduced.last_linear_solve))
        save()
    full_radius, full_error = full.stability(np.asarray(x), np.asarray(u))
    radius, error = reduced.stability(np.asarray(x), np.asarray(u))
    assert max(full_error, error) < 1e-5
    np.testing.assert_allclose(radius, full_radius, rtol=1e-5, atol=1e-8)
    row["stability"] = dict(full_radius=full_radius, reduced_radius=radius, full_error=full_error, reduced_error=error, diagnostics=reduced.last_stability)
    save()
assert report["geometries"][0]["omitted"] > 0
assert report["geometries"][1]["omitted"] < report["geometries"][0]["omitted"]
report.update(status="passed", scope="Full and reduced four-step native linear, transpose and stability solves agree at closed and opened partial-cell geometries, retaining the full native residual gates. This verifies the reduced solver on this fixture; no global case is accepted.")
save()
