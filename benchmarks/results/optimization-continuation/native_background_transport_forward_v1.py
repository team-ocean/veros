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
SP=B/'native-background-transport-forward-v1-specification.json';SPEC=json.loads(SP.read_text())
OUT=B/'native-background-transport-forward-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter()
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
    report.update(settings=dict(model.state.settings.items()),carry_schema=prior['carry_schema'],provenance=collect(dict(setup='native_background_transport_forward_v1',device='cpu'),source_directory=OUT/'sources'))
    check(report['settings']==prior['settings'],'unchanged physical settings')
    for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==prior['provenance'][name],'same runtime '+name)
    initial=restore(prior['initial'],prepared.pack(model.state),report['carry_schema'])
    from veros.core import utilities
    vs=initial.variables
    zbar=jnp.sum(vs.zt*vs.dzt)/jnp.sum(vs.dzt);phi=(vs.zt-zbar)/jnp.max(abs(vs.zt-zbar))
    u=vs.u.at[2,2:4].add(SPEC['circulation_amplitude_m_s']*phi[None,:,None])
    u=u.at[3,2:4].add(-SPEC['circulation_amplitude_m_s']*phi[None,:,None]);u=utilities.enforce_boundaries(u,True)
    divergence=(u[1:,1:]-u[:-1,1:])/(vs.cost[None,1:,None,None]*vs.dxt[1:,None,None,None])
    divergence=divergence+(vs.cosu[None,1:,None,None]*vs.v[1:,1:]-vs.cosu[None,:-1,None,None]*vs.v[1:,:-1])/(vs.cost[None,1:,None,None]*vs.dyt[None,1:,None,None])
    w=jnp.zeros_like(vs.w).at[1:,1:].set(-jnp.cumsum(divergence*vs.dzt[None,None,:,None],axis=2)*vs.maskW[1:,1:,:,None])
    w=utilities.enforce_boundaries(w,True)
    initial=prepared.replace_variables(initial,u=u,w=w);report['initial']=capture('stage-initial',initial)
    a,b=read(report['initial']),read(prior['initial'])
    check(a.keys()==b.keys() and len(a)==150 and all(np.array_equal(a[n],b[n]) for n in a if n not in ('u','w')),'only declared circulation velocity fields change')
    r=(slice(2,4),slice(2,4));h=a['dzt'].astype(np.longdouble)
    div=(a['u'][2:4,2:4].astype(np.longdouble)-a['u'][1:3,2:4].astype(np.longdouble))/(a['cost'][None,2:4,None,None]*a['dxt'][2:4,None,None,None])
    div+=(a['cosu'][None,2:4,None,None]*a['v'][2:4,2:4].astype(np.longdouble)-a['cosu'][None,1:3,None,None]*a['v'][2:4,1:3].astype(np.longdouble))/(a['cost'][None,2:4,None,None]*a['dyt'][None,2:4,None,None])
    ww=a['w'][r].astype(np.longdouble);dw=np.concatenate((ww[:,:,:1],np.diff(ww,axis=2)),axis=2)/h[None,None,:,None]
    residual=float(np.max(abs(div+dw)));scale=float(np.max(abs(div)+abs(dw)))
    check(residual<=500*np.finfo(float).eps*scale,'independent incoming finite-volume continuity')
    check(np.max(abs(ww[:,:,-1]))<=500*np.finfo(float).eps*np.max(abs(ww)),'closed incoming surface transport')
    check(np.all(a['u'][r]==a['u'][r][:,:,:,:1]) and np.all(a['w'][r]==a['w'][r][:,:,:,:1]),'consistent incoming velocity histories')
    report['initial_continuity']=dict(maximum_residual_s_inv=residual,maximum_scale_s_inv=scale,maximum_w_m_s=float(np.max(abs(ww))),maximum_surface_w_m_s=float(np.max(abs(ww[:,:,-1]))),phi=np.asarray(phi).tolist())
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
    report.update(status='measured',stage='complete',decision='Saved native continuation requires independent stage predictor/pressure/CN/physical-bank decomposition before any second step.',scope='V11research source variant with prescribed continuity-consistent incoming circulation, same scalars/energy/forcing and fine timestep. One native step, no ADor new supply law.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','quick_root_residual','stage_tendencies','post_friction_velocity_change','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
