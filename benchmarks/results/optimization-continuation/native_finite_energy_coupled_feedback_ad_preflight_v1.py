"""Native derivatives of the unsheared coupled-rate research policy."""
import hashlib,json,os,time,traceback
from importlib import metadata
from pathlib import Path
os.environ['JAX_PLATFORMS']='cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from native_finite_energy_policy_v1 import simulation
from native_finite_energy_coupled_policy_v3 import install
from veros.core.numerics import calc_initial_conditions_kernel
from veros.routines import tracing_context
ROOT=Path(__file__).resolve().parent;SP=ROOT/'native-finite-energy-coupled-feedback-ad-preflight-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=ROOT/'native-finite-energy-coupled-feedback-ad-preflight-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter()
def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])==item,item['path'];return Path(item['path'])
report=dict(status='running',stage='admission',evaluations=[],products=[],checks=[],native_evaluations=0,AD_calls=0,production_sources_changed=False)
def save():
 report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(value,name,detail=None):
 report['checks'].append(dict(name=name,passed=bool(value),detail=detail));save();assert bool(value),name
def arrays(label,**values):
 path=OUT/(label+'.npz');assert not path.exists();np.savez_compressed(path,**{k:np.asarray(v) for k,v in values.items()});assert sum(x.stat().st_size for x in OUT.glob('*.npz'))<=SPEC['budget']['maximum_saved_bytes'];return ref(path)
def request(label,ad=False):
 report['stage']=label;report['native_evaluations']+=1;report['AD_calls']+=int(ad)
 report['conservative_column_TS_pair_bound']=1024*report['native_evaluations'];assert report['native_evaluations']<=12 and report['AD_calls']<=3 and report['conservative_column_TS_pair_bound']<=SPEC['budget']['maximum_column_TS_solve_pairs'];save()
save()
try:
 audit=json.loads(checked(SPEC['primal_verification']).read_text());check(audit['status']=='verified','verified native coupled primal')
 parent=json.loads(checked(audit['parent']).read_text());checked(SPEC['policy']);checked(SPEC['simulation_helper'])
 prior_spec=json.loads(checked(SPEC['primal_primary_spec']).read_text())
 for source in prior_spec['native_sources']:checked(source)
 original_audit=json.loads(checked(prior_spec['primal_reference_verification']).read_text());original=json.loads(checked(original_audit['parent']).read_text())
 for name in ('jax','jaxlib','numpy','scipy'):check(metadata.version(name)==original['provenance']['versions'][name],'original runtime version '+name)
 policy=install();check(policy['helper']==SPEC['policy'],'exact candidate policy');report['policy']=policy
 model=simulation(dt_seconds=SPEC['dt_seconds'],energy_multiplier=SPEC['energy_multiplier'],prandtl=1.);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);initial=prepared.pack(model.state);report['settings']=dict(model.state.settings.items())
 def controlled(z):
  vs=initial.variables;mean=jnp.sum(vs.temp*vs.dzt[None,None,:,None],axis=2,keepdims=True)/jnp.sum(vs.dzt)
  carry=prepared.replace_variables(initial,tke=vs.tke*jnp.exp(z[0]),temp=vs.temp+jnp.expm1(z[1])*(vs.temp-mean)*vs.maskT[...,None])
  state=prepared._make_state(carry.variables)
  with tracing_context(),state.variables.unlock():state.variables.update(calc_initial_conditions_kernel(state))
  return carry._replace(variables=state.variables)
 def features(endpoint):
  vs=endpoint.variables;sl=(slice(2,-2),slice(2,-2),slice(None),vs.tau);nominal=vs.kappaM/vs.Prandtlnumber
  factors=vs.kappaH[2:-2,2:-2,:-1]/nominal[2:-2,2:-2,:-1]
  return jnp.concatenate((vs.temp[sl].ravel(),(vs.salt[sl]-35).ravel(),(vs.tke[sl]/1e-6).ravel(),factors.ravel()))
 def response(z):
  endpoint,_=prepared.step(controlled(z));return features(endpoint)
 point=jnp.zeros(2);request('baseline');start=controlled(point);endpoint,_=prepared.step(start);prepared.check_status(endpoint);baseline=np.asarray(features(endpoint))
 report['baseline_input']=arrays('baseline-input',**dict(start.variables.items()));report['baseline_endpoint']=arrays('baseline-endpoint',**dict(endpoint.variables.items()));report['baseline_features']=arrays('baseline-features',values=baseline)
 with np.load(checked(parent['initial']),allow_pickle=False) as a,np.load(checked(report['baseline_input']),allow_pickle=False) as b:
  check(set(b.files).issubset(a.files) and len(b.files)==98 and all(np.array_equal(a[n],b[n]) for n in b.files),'controlled zero input replay')
 with np.load(checked(parent['endpoint']),allow_pickle=False) as a,np.load(checked(report['baseline_endpoint']),allow_pickle=False) as b:
  check(set(b.files).issubset(a.files) and len(b.files)==98 and all(np.array_equal(a[n],b[n]) for n in b.files),'coupled primal endpoint replay')
 check(np.isfinite(baseline).all() and np.min(baseline[32:48])>=0 and np.all((baseline[48:] > 0)&(baseline[48:]<1)),'finite stable baseline')
 columns=[]
 for index in range(2):
  request('JVP-'+str(index),ad=True);primal,tangent=jax.jvp(response,(point,),(jnp.eye(2)[index],));primal,tangent=np.asarray(primal),np.asarray(tangent);columns.append(tangent)
  report['products'].append(dict(kind='JVP',index=index,arrays=arrays('JVP-'+str(index),primal=primal,tangent=tangent)))
  check(np.allclose(primal,baseline,rtol=1e-10,atol=1e-9) and np.isfinite(tangent).all(),'native JVP primal replay '+str(index))
 jac=np.stack(columns,axis=1);seed=np.cos(np.arange(len(baseline))+.5);seed/=np.linalg.norm(seed);request('VJP',ad=True);primal,pullback=jax.vjp(response,point);gradient=np.asarray(pullback(jnp.asarray(seed))[0]);target=seed@jac
 report['products'].append(dict(kind='VJP',arrays=arrays('VJP',primal=primal,seed=seed,gradient=gradient,jacobian=jac)))
 check(np.allclose(primal,baseline,rtol=1e-10,atol=1e-9) and np.isfinite(gradient).all() and np.allclose(gradient,target,rtol=1e-5,atol=1e-9),'complete native transpose',dict(gradient=gradient.tolist(),forward=target.tolist()))
 for index in range(2):
  for epsilon in (1e-3,3e-4):
   pair=[]
   for sign in (1,-1):
    label=f'FD-{index}-{epsilon}-{sign}';request(label);z=np.eye(2)[index]*epsilon*sign;before=controlled(jnp.asarray(z));after,_=prepared.step(before);prepared.check_status(after);values=np.asarray(features(after));pair.append(values)
    report['evaluations'].append(dict(label=label,index=index,epsilon=epsilon,sign=sign,arrays=arrays(label,controls=z,features=values),initial=arrays(label+'-input',**dict(before.variables.items())),endpoint=arrays(label+'-endpoint',**dict(after.variables.items()))))
    check(np.isfinite(values).all() and np.min(values[32:48])>=0 and np.all((values[48:]>0)&(values[48:]<1)),'finite physical endpoint '+label)
   fd=(pair[0]-pair[1])/(2*epsilon);bounds=((0,16),(16,32),(32,48),(48,60));errors=[float(np.linalg.norm(fd[a:b]-jac[a:b,index])) for a,b in bounds];norms=[float(np.linalg.norm(jac[a:b,index])) for a,b in bounds]
   check(all(e<=1e-8+.002*n for e,n in zip(errors,norms)),f'original group differences {index} {epsilon}',dict(errors=errors,norms=norms))
 report.update(status='measured',stage='complete',decision='Amplified first-step products pass the unchanged original gates. Independent saved reconstruction is required before separate full-hour sensitivity admission; no complete trajectory derivative or production support follows.')
except Exception as error:report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','stage','seconds','native_evaluations','AD_calls','error')}),flush=True)
