"""Measure constant-field and inventory behavior before enabling partial-cell energies."""

from pathlib import Path
import hashlib
import json
import sys
import time

from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax.numpy as jnp
import numpy as np
from veros.core import advection
from veros.routines import tracing_context
from benchmarks.ad_demos.provenance import collect
sys.path.insert(0, str(Path('test').resolve()))
from partial_energy_test import flow_state

root = Path(__file__).parent
directory = root / 'wgrid-transport-correction-scaled'
assert not directory.exists()
directory.mkdir()
started = time.perf_counter()

def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

report = dict(status='running', producer=reference(Path(__file__)),
              fixture=reference(Path('test/partial_energy_test.py')), cases=[],
              new_long_integrations=0,
              provenance=collect(dict(setup='adjusted_basin'), source_directory=directory/'sources'))
output = directory / 'products.json'

def save():
    report['seconds'] = time.perf_counter()-started
    output.write_text(json.dumps(report, indent=2)+'\n')

save()
for partial in (False, True):
    state = flow_state(partial)
    vs = state.variables
    with tracing_context(), vs.unlock():
        original_u, original_v = vs.u, vs.v
        if partial:
            vs.u = original_u * vs.hfacU[..., None]
            vs.v = original_v * vs.hfacV[..., None]
        vs.update(advection.calculate_velocity_on_wgrid_kernel(state))
        vs.u, vs.v = original_u, original_v
        vs.u_wgrid = vs.u_wgrid.at[..., -1].multiply(2)
        vs.v_wgrid = vs.v_wgrid.at[..., -1].multiply(2)
    nominal = jnp.broadcast_to(vs.dzw, vs.maskW.shape).at[..., -1].multiply(0.5)
    volume = vs.area_t[..., None] * nominal * vs.maskW
    row = dict(partial_cells=partial, scalars=[])
    report['cases'].append(row)
    for scheme in ('upwind', 'superbee'):
        for field in ('constant', 'random'):
            values = jnp.ones(vs.maskW.shape) if field == 'constant' else jnp.asarray(np.random.default_rng(1715).uniform(0.5, 1.5, size=vs.maskW.shape))
            with tracing_context():
                fe, fn, ft = getattr(advection, 'adv_flux_'+scheme+'_wgrid')(state, values)
            divergence = ((fe[2:-2,2:-2]-fe[1:-3,2:-2])/(vs.cost[None,2:-2,None]*vs.dxt[2:-2,None,None])
                          +(fn[2:-2,2:-2]-fn[2:-2,1:-3])/(vs.cost[None,2:-2,None]*vs.dyt[None,2:-2,None]))
            vertical = ft-jnp.pad(ft[..., :-1], ((0,0),(0,0),(1,0)))
            tendency = -(vs.maskW[2:-2,2:-2]*(divergence+vertical[2:-2,2:-2]/nominal[2:-2,2:-2]))
            budget = jnp.sum(volume[2:-2,2:-2]*tendency)
            absolute = jnp.sum(volume[2:-2,2:-2]*jnp.abs(tendency))
            flux_scale = (jnp.sum(jnp.abs(fe[2:-2,2:-2])*vs.dyt[None,2:-2,None]*nominal[2:-2,2:-2])
                          +jnp.sum(jnp.abs(fn[2:-2,2:-2])*vs.dxt[2:-2,None,None]*nominal[2:-2,2:-2])
                          +jnp.sum(jnp.abs(ft[2:-2,2:-2])*vs.area_t[2:-2,2:-2,None]))
            result = dict(flux_scale=float(flux_scale), flux_relative_inventory_residual=float(abs(budget)/jnp.maximum(flux_scale,1)),scheme=scheme, field=field, maximum_tendency=float(jnp.max(jnp.abs(tendency))),
                          top_layer_maximum=float(jnp.max(jnp.abs(tendency[..., -1]))),
                          interior_maximum=float(jnp.max(jnp.abs(tendency[..., :-1]))),
                          inventory_tendency=float(budget),
                          relative_inventory_residual=float(abs(budget)/jnp.maximum(absolute,1)))
            row['scalars'].append(result)
            snapshot = directory/f'{partial}-{scheme}-{field}.npz'
            np.savez_compressed(snapshot,values=np.asarray(values),
                                tendency=np.asarray(tendency),volume=np.asarray(volume[2:-2,2:-2]),
                                u_wgrid=np.asarray(vs.u_wgrid),v_wgrid=np.asarray(vs.v_wgrid),w_wgrid=np.asarray(vs.w_wgrid),fe=np.asarray(fe),fn=np.asarray(fn),ft=np.asarray(ft))
            result["snapshot"] = reference(snapshot)
            save()
    fraction_u, fraction_v = (vs.hfacU, vs.hfacV) if partial else (vs.maskU, vs.maskV)
    native_u = jnp.sum(vs.u[...,vs.tau]*vs.dzt*vs.maskU, axis=2)
    native_v = jnp.sum(vs.v[...,vs.tau]*vs.dzt*vs.maskV, axis=2)
    physical_u = jnp.sum(vs.u[...,vs.tau]*vs.dzt*fraction_u, axis=2)
    physical_v = jnp.sum(vs.v[...,vs.tau]*vs.dzt*fraction_v, axis=2)
    reconstructed_u = jnp.sum(vs.u_wgrid*nominal, axis=2)
    reconstructed_v = jnp.sum(vs.v_wgrid*nominal, axis=2)
    row['column_transport'] = dict(nominal_u_error=float(jnp.max(abs(reconstructed_u-native_u))),
                                   nominal_v_error=float(jnp.max(abs(reconstructed_v-native_v))),
                                   occupied_u_error=float(jnp.max(abs(reconstructed_u-physical_u))),
                                   occupied_v_error=float(jnp.max(abs(reconstructed_v-physical_v))),
                                   surface_w_maximum=float(jnp.max(abs(vs.w_wgrid[2:-2,2:-2,-1]))))
    for scalar in row['scalars']:
        assert scalar['flux_relative_inventory_residual'] < 1e-13
        if scalar['field'] == 'constant':
            assert scalar['maximum_tendency'] < 1e-18, scalar
    assert row['column_transport']['occupied_u_error'] < 1e-12
    assert row['column_transport']['occupied_v_error'] < 1e-12
    assert row['column_transport']['surface_w_maximum'] < 1e-12
    save()
report.update(status='passed', scope='Isolated correction pilot: construct W-grid transports from occupied U/V face transports and divide surface horizontal transports by the native half-cell quadrature. Original scalar flux kernels and W-grid energy quadrature are retained. Every full/partial and upwind/Superbee constant-field, column-transport, closed-surface and inventory gate passes. No production source or partial-cell turbulence guard is changed; this does not establish complete TKE/EKE support or long-trajectory derivatives.')
save()
print(json.dumps(dict(seconds=report['seconds'],cases=report['cases']),indent=2))
