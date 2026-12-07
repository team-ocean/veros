"""Native isolated-column test of boundary PE input versus turbulence work."""
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
os.environ['JAX_PLATFORMS']='cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from native_finite_energy_policy_v1 import simulation
from veros.core import thermodynamics,tke

B=Path(__file__).resolve().parent
SP=B/'native-surface-boundary-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-surface-boundary-v1-cpu'
OUT.mkdir(exist_ok=False)
START=time.perf_counter()
report=dict(status='running',stage='admission',cases=[],native_operator_calls=0,full_model_steps=0,AD_calls=0,snapshot_bytes=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']


def save():
    report['seconds']=time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')


def snapshot(path,vs):
    values={n:np.asarray(v) for n,v in vs.items()}
    assert all(np.isfinite(v).all() for v in values.values())
    np.savez_compressed(path,**values)
    report['snapshot_bytes']+=path.stat().st_size
    assert report['snapshot_bytes']<=SPEC['budget']['snapshot_bytes']
    return ref(path)


def call(state,kernel,*args):
    output=kernel(state,*args);jax.block_until_ready(output)
    with state.variables.unlock():state.variables.update(output)
    report['native_operator_calls']+=1
    assert report['native_operator_calls']<=SPEC['budget']['native_operator_calls']


report.update(producer=ref(__file__),specification=ref(SP))
save()
try:
    checked(SPEC['producer']);checked(SPEC['simulation_helper'])
    for item in SPEC['native_sources']:checked(item)
    model=simulation(dt_seconds=SPEC['dt_seconds'],energy_multiplier=0.,shear_amplitude=0.,prandtl=1.)
    state=model.state;vs=state.variables
    with state.settings.unlock():state.settings.alpha_tke=SPEC['alpha_tke']
    call(state,tke.set_tke_diffusivities_kernel)
    original=dict(vs.items())
    report.update(settings=dict(state.settings.items()),provenance=collect(dict(setup='native_surface_boundary_v1',device='cpu'),source_directory=OUT/'sources'))
    for trial in SPEC['trials']:
        report['stage']=trial['label'];directory=OUT/trial['label'];directory.mkdir()
        with vs.unlock():
            for n,v in original.items():setattr(vs,n,v)
            vs.forc_temp_surface=jnp.asarray(trial['surface_temperature_flux'])*vs.maskT[...,-1]
            vs.forc_salt_surface=jnp.zeros_like(vs.forc_salt_surface)
            vs.kappaH=trial['tracer_diffusivity']*vs.maskW
            vs.kappaM=SPEC['momentum_diffusivity']*vs.maskW
        initial=snapshot(directory/'initial.npz',vs)
        call(state,thermodynamics.vertmix_tempsalt)
        call(state,thermodynamics.calc_eq_of_state,int(vs.taup1))
        call(state,thermodynamics.surf_densityf)
        call(state,thermodynamics.diag_P_diss_v)
        tracer=snapshot(directory/'tracer-diagnostics.npz',vs)
        after_tracer=dict(vs.items())
        call(state,tke.integrate_tke_kernel)
        legacy=snapshot(directory/'legacy-tke.npz',vs)
        with vs.unlock():
            for n,v in after_tracer.items():setattr(vs,n,v)
            vs.P_diss_v=vs.P_diss_v.at[...,-1].set(0.)
        call(state,tke.integrate_tke_kernel)
        internal=snapshot(directory/'interior-only-tke.npz',vs)
        report['cases'].append(dict(**trial,initial=initial,tracer_diagnostics=tracer,legacy_tke=legacy,interior_only_tke=internal))
        save()
    assert len(report['cases'])==6 and report['native_operator_calls']==37
    report.update(status='measured',stage='complete',scope=SPEC['scope'],decision='Native operator captures complete. Independent dense tracer/TKE equations, linear-EOS PE and boundary-input recovery required before interpreting the source split.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_operator_calls','seconds','error')}))
