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
from native_midpoint_background_policy_v13 import install
B=Path(__file__).resolve().parent
SP=B/'native-background-transport-continuation-v3-specification.json';SPEC=json.loads(SP.read_text())
OUT=B/'native-background-transport-continuation-v3-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter()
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
    pressure_proof=json.loads(checked(SPEC['pressure_source_verification']).read_text());check(pressure_proof['stage_composition_admitted'],'V11pressure source repair verified')
    for name in ('policy','primitive','simulation_helper','carry_helper'):checked(SPEC[name])
    for item in SPEC['native_sources']:checked(item)
    source=checked(SPEC['carry_helper']);nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'snapshot','restore'}]
    assert len(nodes)==2;exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
    report['policy']={n:v for n,v in install().items() if not callable(v)}
    model=simulation(dt_seconds=SPEC['dt_seconds']);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
    report.update(settings=dict(model.state.settings.items()),carry_schema=prior['carry_schema'],provenance=collect(dict(setup='native_background_transport_continuation_v3',device='cpu'),source_directory=OUT/'sources'))
    check(report['settings']==prior['settings'],'unchanged physical settings')
    for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==prior['provenance'][name],'same runtime '+name)
    proof=json.loads(checked(SPEC['resume_verification']).read_text());check(proof['stage_composition_admitted'],'previous V12stage independently verified')
    failed=json.loads(checked(SPEC['counterexample']).read_text())
    initial=restore(failed['initial'],prepared.pack(model.state),report['carry_schema'])
    report['initial']=capture('stage-initial',initial)
    a,b=read(report['initial']),read(failed['initial'])
    check(a.keys()==b.keys() and len(a)==150 and all(np.array_equal(a[n],b[n]) for n in a),'exact complete saved endpoint resumed')
    r=(slice(2,4),slice(2,4));h=a['dzt'].astype(np.longdouble)
    div=(a['u'][2:4,2:4].astype(np.longdouble)-a['u'][1:3,2:4].astype(np.longdouble))/(a['cost'][None,2:4,None,None]*a['dxt'][2:4,None,None,None])
    div+=(a['cosu'][None,2:4,None,None]*a['v'][2:4,2:4].astype(np.longdouble)-a['cosu'][None,1:3,None,None]*a['v'][2:4,1:3].astype(np.longdouble))/(a['cost'][None,2:4,None,None]*a['dyt'][None,2:4,None,None])
    ww=a['w'][r].astype(np.longdouble);dw=np.concatenate((ww[:,:,:1],np.diff(ww,axis=2)),axis=2)/h[None,None,:,None]
    residual=float(np.max(abs(div+dw)));scale=float(np.max(abs(div)+abs(dw)))
    check(residual<=500*np.finfo(float).eps*scale,'independent incoming finite-volume continuity')
    t0,tm=int(a['tau']),int(a['taum1']);surface_rate=(a['psi'][r][:,:,t0].astype(np.longdouble)-a['psi'][r][:,:,tm].astype(np.longdouble))/(report['settings']['grav']*SPEC['dt_seconds'])
    check(np.max(abs(ww[:,:,-1,t0]-surface_rate))<=500*np.finfo(float).eps*np.max(abs(ww[:,:,:,t0])),'verified incoming native free-surface kinematics')
    report['initial_continuity']=dict(maximum_residual_s_inv=residual,maximum_scale_s_inv=scale,maximum_w_m_s=float(np.max(abs(ww))),maximum_surface_w_m_s=float(np.max(abs(ww[:,:,-1]))))
    report.update(stage='single-active-stage-continuation',native_evaluations=1);save()
    endpoint,_=prepared.step(initial);report['endpoint']=capture('stage-endpoint',endpoint);prepared.check_status(endpoint)
    b=read(report['endpoint']);t0,t1=int(a['tau']),int(b['tau']);dt=SPEC['dt_seconds'];r=(slice(2,4),slice(2,4))
    check(a.keys()==b.keys() and all(np.isfinite(b[n]).all() and a[n].dtype==b[n].dtype and a[n].shape==b[n].shape for n in a),'complete finite150field stage pair')
    check(float(b['time']-a['time'])==dt and int(b['itt'])==int(a['itt'])+1,'one continuation step')
    check(np.all(b['tke'][r][:,:,:,t1]>=0) and np.all(b['research_background_energy']>=0),'nonnegative physical/background energy')
    report['stage_tendencies']={n:float(np.max(abs(b[n][r][:,:,:,t0]))*dt) for n in ('du','dv','dtemp','dsalt')}
    report['post_friction_velocity_change']={n:float(np.max(abs(b[n][r][:,:,:,t1]-a[n][r][:,:,:,t0]-dt*b['d'+n+'_mix'][r]))) for n in ('u','v')}
    report.update(status='measured',stage='complete',decision='Saved native continuation requires independent stage predictor/pressure/CN/physical-bank decomposition before any second step.',scope='V13research periodic-bank variant, second successive step from verified resolved-circulation endpoint. Complete150field carry and actual evolved AB/pressure histories; no new law or AD.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','quick_root_residual','stage_tendencies','post_friction_velocity_change','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
