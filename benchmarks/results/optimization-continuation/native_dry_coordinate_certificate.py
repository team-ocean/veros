"""Check every omitted input column before proposing wet-coordinate Krylov storage."""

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
output = root / "native-dry-coordinate-certificate-verified.json"
assert not output.exists()
started = time.perf_counter()
report = dict(status="running", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), geometries=[], completed_case=False)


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

    @jax.jit
    def constructed_norm(direction):
        tangent = jax.jvp(model.construct, (x, u), (direction, jnp.zeros_like(u)))[1]
        values = [jnp.max(jnp.abs(value), initial=0) for value in jax.tree.leaves(tangent) if value.dtype != jax.dtypes.float0]
        return jnp.max(jnp.stack(values))

    for index in omitted:
        direction = jnp.zeros_like(x).at[index].set(1)
        assert float(constructed_norm(direction)) == 0
        row["checked_columns"] += 1
    row["construct_all_omitted_columns_zero"] = True
    direction = np.sin(np.arange(x.size) + 1)
    product = np.asarray(model.product(x, u, direction, jnp.zeros_like(u)))
    dry_product = np.asarray(model.product(x, u, (~active).astype(float), jnp.zeros_like(u)))
    transpose, _ = model.transpose(x, u, direction)
    assert np.isfinite(product).all() and np.isfinite(transpose).all()
    assert np.all(product[~active] == 0) and np.all(np.asarray(transpose)[~active] == 0)
    assert np.all(dry_product == 0)
    row.update(native_product_omitted_rows_zero=True, native_transpose_omitted_rows_zero=True, native_dry_product_zero=True)
    save()
assert report["geometries"][0]["omitted"] > 0
assert report["geometries"][1]["omitted"] < report["geometries"][0]["omitted"]
report.update(status="passed", scope="Every dry-state input basis column vanishes in native construction at the tested four-by-four partial-cell geometry. Complete four-step native products and transpose products preserve the corresponding zero support. Reopening the dry cell updates support. This verifies a fixture coordinate projection only; no reduced solver or global case is accepted.")
save()
