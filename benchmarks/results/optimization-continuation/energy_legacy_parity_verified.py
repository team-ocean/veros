"""Compare unaffected full-cell energy paths with archived Python kernels."""

from pathlib import Path
import hashlib,json,time,types,sys,zipfile
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from veros.core import diffusion,thermodynamics
from veros.routines import tracing_context
sys.path.insert(0,str(Path('test').resolve()))
from bathymetry_helpers import make_simulation

root=Path(__file__).parent
path=root/'energy-legacy-parity-verified.json'
assert not path.exists()
started=time.perf_counter()
report=dict(status='running',provenance=collect(dict(setup='energy_legacy_parity',device='cpu'),source_directory=root/'sources'),
            probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parents=[],cases=[],
            scope='Archived Python comparison of full-cell enthalpy advection, including halos and TKE redistribution, and bulk source projection. The intended one-layer source correction is assessed separately; this is not a PyOM-library run.')
def save():
    report['seconds']=time.perf_counter()-started
    write_result(path,report)
save()
old_modules={}
for name,parent_name in [('diffusion','energy-projection-before-corrected-fixture.json'),('thermodynamics','energy-advection-before.json')]:
    parent=root/parent_name
    record=json.loads(parent.read_text())
    source_name=f'veros/core/{name}.py'
    with zipfile.ZipFile(record['provenance']['source_snapshot']) as archive:source=archive.read(source_name)
    assert hashlib.sha256(source).hexdigest()==record['provenance']['source_sha256'][source_name]
    module=types.ModuleType('veros.core._energy_legacy_'+name)
    sys.modules[module.__name__]=module
    exec(compile(source,source_name,'exec'),module.__dict__)
    old_modules[name]=module
    report['parents'].append(dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(source).hexdigest()))
for tke in (False,True):
    for superbee in (False,True):
        simulation=make_simulation(partial_cells=False,wind=0,bottom_indices=np.tile(np.array([0,1,2,3,4]),(8,2)),
                                   enable_conserve_energy=True,enable_tke=tke,enable_superbee_advection=superbee)
        state=simulation.state
        rng=np.random.default_rng(66)
        with state.variables.unlock():
            vs=state.variables
            vs.Hd=jnp.asarray(rng.normal(size=vs.Hd.shape))*vs.maskT[...,None]
            vs.dHd=jnp.asarray(rng.normal(size=vs.dHd.shape))
            for name,mask in [('u',vs.maskU),('v',vs.maskV),('w',vs.maskW)]:
                value=getattr(vs,name)
                setattr(vs,name,1e-3*jnp.asarray(rng.normal(size=value.shape))*mask[...,None])
            if tke:vs.tke=jnp.ones_like(vs.tke)*vs.maskW[...,None]*1e-4
        with tracing_context():
            old=old_modules['thermodynamics'].advect_temp_salt_enthalpy(state)
            new=thermodynamics.advect_temp_salt_enthalpy(state)
            source=jnp.asarray(rng.normal(size=vs.maskT.shape))*vs.maskT
            old_source=old_modules['diffusion'].dissipation_on_wgrid(state,source,vs.kbot)
            new_source=diffusion.dissipation_on_wgrid(state,source,vs.kbot)
        differences={}
        for key in old._fields:
            a,b=np.asarray(getattr(old,key)),np.asarray(getattr(new,key))
            assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
            differences[key]=float(np.max(abs(a-b)))
            np.testing.assert_allclose(a,b,rtol=2e-13,atol=1e-14,err_msg=key)
        bulk=np.asarray((vs.kbot>0)&(vs.kbot<state.settings.nz))
        np.testing.assert_array_equal(np.asarray(old_source)[bulk],np.asarray(new_source)[bulk])
        report['cases'].append(dict(tke=tke,superbee=superbee,advection_max_differences=differences,bulk_projection_bitwise_equal=True))
        save()
report['status']='passed'
save()
