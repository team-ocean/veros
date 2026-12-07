"""First continuation of the admitted nonuniform native state."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from native_background_simulation_v1 import simulation
from native_midpoint_background_policy_v11 import install
B=Path(__file__).resolve().parent
SP=B/'native-background-stage-forward-v2-specification.json';SPEC=json.loads(SP.read_text())
OUT=B/'native-background-stage-forward-v2-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter()
report=dict(status='running',stage='admission',checks=[],native_evaluations=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.))


def ref(p):
    p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])

def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}

def save():
    report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')

def check(value,name,detail=None):
    report['checks'].append(dict(name=name,passed=bool(value),detail=detail));save();assert bool(value),name

def capture(label,carry):
    item,schema=snapshot(OUT/(label+'.npz'),carry);assert schema==report['carry_schema'];return item

report.update(producer=ref(__file__),specification=ref(SP));save()
try:
    checked(SPEC['producer']);admission=json.loads(checked(SPEC['spatial_admission']).read_text());check(admission['spatial_products_admitted'],'spatial physical/products admitted')
    prior=json.loads(checked(SPEC['prior']).read_text())
    for name in ('policy','primitive','simulation_helper','carry_helper'):checked(SPEC[name])
    for item in SPEC['native_sources']:checked(item)
    source=checked(SPEC['carry_helper']);nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'snapshot','restore'}]
    assert len(nodes)==2;exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
    report['policy']={n:v for n,v in install().items() if not callable(v)}
    model=simulation(dt_seconds=SPEC['dt_seconds']);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
    report.update(settings=dict(model.state.settings.items()),carry_schema=prior['carry_schema'],provenance=collect(dict(setup='native_background_stage_forward_v2',device='cpu'),source_directory=OUT/'sources'))
    check(report['settings']==prior['settings'],'unchanged physical settings')
    for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==prior['provenance'][name],'same runtime '+name)
    initial=restore(prior['endpoint'],prepared.pack(model.state),report['carry_schema']);report['initial']=capture('stage-initial',initial)
    a,b=read(report['initial']),read(prior['endpoint']);check(a.keys()==b.keys() and len(a)==150 and all(np.array_equal(a[n],b[n]) for n in a),'exact saved spatial endpoint resumed')
    report.update(stage='single-active-stage-continuation',native_evaluations=1);save()
    endpoint,_=prepared.step(initial);report['endpoint']=capture('stage-endpoint',endpoint);prepared.check_status(endpoint)
    b=read(report['endpoint']);t0,t1=int(a['tau']),int(b['tau']);dt=SPEC['dt_seconds'];r=(slice(2,4),slice(2,4))
    check(a.keys()==b.keys() and all(np.isfinite(b[n]).all() and a[n].dtype==b[n].dtype and a[n].shape==b[n].shape for n in a),'complete finite150field stage pair')
    check(float(b['time']-a['time'])==dt and int(b['itt'])==int(a['itt'])+1,'one continuation step')
    check(np.all(b['tke'][r][:,:,:,t1]>=0) and np.all(b['research_background_energy']>=0),'nonnegative physical/background energy')
    gamma=report['settings']['c_eps']*np.sqrt(.5*(a['Nsqr'][r][:,:,:,t0]+b['Nsqr'][r][:,:,:,t1])/2)
    mean=b['tke_diss'][r]/gamma;target=report['settings']['c_k']*np.sqrt(2/(.5*(a['Nsqr'][r][:,:,:,t0]+b['Nsqr'][r][:,:,:,t1])))*mean
    report['quick_root_residual']=float(np.max(abs(b['kappaM'][r]-target)/np.maximum(b['kappaM'][r],target)))
    report['stage_tendencies']={n:float(np.max(abs(b[n][r][:,:,:,t0]))*dt) for n in ('du','dv','dtemp','dsalt')}
    report['post_friction_velocity_change']={n:float(np.max(abs(b[n][r][:,:,:,t1]-a[n][r][:,:,:,t0]-dt*b['d'+n+'_mix'][r]))) for n in ('u','v')}
    report.update(status='measured',stage='complete',decision='Saved native continuation requires independent stage predictor/pressure/CN/physical-bank decomposition before any second step.',scope='V11friction-source research variant, same fine timestep and exact saved spatial endpoint, one repair trial; no AD, new control, supply law or graph instrumentation.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','quick_root_residual','stage_tendencies','post_friction_velocity_change','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
