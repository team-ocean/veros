"""One native primal step for the separate coupled-rate research policy."""
import hashlib,json,os,time,traceback
from importlib import metadata
from pathlib import Path
os.environ.update(JAX_PLATFORMS='cpu')
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import numpy as np
from native_finite_energy_policy_v1 import simulation
from native_finite_energy_coupled_policy_v1 import install

ROOT=Path(__file__).resolve().parent;SPEC_PATH=ROOT/'native-finite-energy-coupled-primal-v1-specification.json';SPEC=json.loads(SPEC_PATH.read_text());OUT=ROOT/'native-finite-energy-coupled-primal-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter()
report=dict(status='running',stage='admission',native_steps=0,AD_calls=0,checks=[],production_sources_changed=False)
def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])==item,item['path'];return Path(item['path'])
def check(value,name):
 report['checks'].append(dict(name=name,passed=bool(value)));assert bool(value),name
def arrays(label,carry):
 path=OUT/(label+'.npz');assert not path.exists();np.savez_compressed(path,**{name:np.asarray(value) for name,value in carry.variables.items()});return ref(path)
try:
 root_audit=json.loads(checked(SPEC['saved_root_verification']).read_text());check(root_audit['status']=='verified','verified saved root')
 jac_audit=json.loads(checked(SPEC['saved_jacobian_verification']).read_text());check(jac_audit['status']=='verified','verified local Jacobian')
 expected=json.loads(checked(root_audit['parent']).read_text());primal_audit=json.loads(checked(SPEC['primal_reference_verification']).read_text());primal=json.loads(checked(primal_audit['parent']).read_text());old=next(x for x in primal['runs'] if x['label']=='limited-1')
 checked(SPEC['policy']);checked(SPEC['simulation_helper'])
 for name in ('jax','jaxlib','numpy','scipy'):check(metadata.version(name)==primal['provenance']['versions'][name],'original runtime version '+name)
 for item in SPEC['native_sources']:checked(item)
 policy=install();check(policy['helper']==SPEC['policy'],'exact candidate policy');report['policy']=policy
 model=simulation(prandtl=1.);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);carry=prepared.pack(model.state)
 report['initial']=arrays('initial',carry)
 with np.load(checked(old['initial']),allow_pickle=False) as original,np.load(checked(report['initial']),allow_pickle=False) as actual:
  check(set(actual.files)==set(original.files),'original full initial field schema')
  for name in actual.files:check(np.array_equal(actual[name],original[name]),'original initial field '+name)
 report['stage']='native_step';report['native_steps']+=1;check(report['native_steps']<=1,'single native step budget')
 final,_=prepared.step(carry);prepared.check_status(final);report['endpoint']=arrays('endpoint',final)
 settings=dict(model.state.settings.items());report['settings']={k:settings[k] for k in SPEC['recorded_settings']}
 with np.load(checked(report['initial']),allow_pickle=False) as a,np.load(checked(report['endpoint']),allow_pickle=False) as b:
  for name in b.files:check(np.isfinite(b[name]).all(),'finite endpoint '+name)
  t0,t1=int(a['tau']),int(b['tau']);check(float(b['time']-a['time'])==3600.,'original one-hour horizon')
  check(not np.any(a['u']) and not np.any(a['v']),'unsheared initial tile')
  energy=a['tke'][2:4,2:4,:,t0].astype(np.longdouble);new=b['tke'][2:4,2:4,:,t1].astype(np.longdouble)
  kappa=b['kappaH'][2:4,2:4].astype(np.longdouble);nominal=(b['kappaM']/b['Prandtlnumber'])[2:4,2:4].astype(np.longdouble)
  factor=np.divide(kappa[...,:-1],nominal[...,:-1],out=np.zeros_like(kappa[...,:-1]),where=nominal[...,:-1]>0)
  target=np.asarray(expected['starts'][0]['root']);check(np.allclose(factor,target,rtol=1e-8,atol=1e-11),'saved independent coupled root')
  work=np.longdouble(settings['dt_tracer'])*kappa*b['Nsqr'][2:4,2:4,:,t1].astype(np.longdouble);work[...,-1]=0
  heat=np.longdouble(settings['dt_mom'])*b['tke_diss'][2:4,2:4].astype(np.longdouble)
  error=float(np.max(abs(energy-new-work-heat))/np.max(abs(energy)));check(error<=500*np.finfo(float).eps,'per-W coupled bank identity')
  check(np.min(new)>=0 and np.min(heat)>=0 and np.min(work)>=0,'positive banks and sinks')
  width=b['dzw'].astype(np.longdouble).copy();width[-1]/=2;volume=np.longdouble(settings['rho_0'])*b['area_t'][2:4,2:4,None].astype(np.longdouble)*width*b['maskW'][2:4,2:4]
  totals=dict(initial_bank_J=float(np.sum(energy*volume)),work_J=float(np.sum(work*volume)),heat_J=float(np.sum(heat*volume)),remaining_bank_J=float(np.sum(new*volume)))
  for name,value in totals.items():check(abs(value-expected['allocation'][name])<=1e-8*expected['allocation']['initial_bank_J'],'saved coupled allocation '+name)
  h=b['dzt'].astype(np.longdouble);area=b['area_t'][2:4,2:4,None].astype(np.longdouble);dT=b['temp'][2:4,2:4,:,t1].astype(np.longdouble)-a['temp'][2:4,2:4,:,t0].astype(np.longdouble);dS=b['salt'][2:4,2:4,:,t1].astype(np.longdouble)-a['salt'][2:4,2:4,:,t0].astype(np.longdouble)
  pe=float(np.longdouble(settings['grav'])*np.longdouble(1024)*np.sum((-np.longdouble(1.67e-4)*dT+np.longdouble(.78e-3)*dS)*h*b['zt'].astype(np.longdouble)*area))
  check(abs(pe-totals['work_J'])<=expected['allocation']['PE_recovery_bound_J'],'independent potential-energy work')
  for name in ('temp','salt'):
   x=a[name][2:4,2:4,:,t0].astype(np.longdouble);y=b[name][2:4,2:4,:,t1].astype(np.longdouble);weight=area*h
   check(abs(np.sum((y-x)*weight))<=1e-12*(abs(np.sum(x*weight))+1),'conserved tracer '+name)
  report['physical']=dict(factors=np.asarray(factor,dtype=float).tolist(),bank_relative_error=error,potential_energy_change_J=pe,totals=totals)
 report.update(status='measured',stage='complete',decision='One unsheared stable linear-EOS native research step matches the saved coupled-rate root and budget screen. No native derivative, temporal-convergence, active-boundary, nonlinear-EOS or production-support claim follows.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report.get(k) for k in ('status','stage','native_steps','seconds','error')}),flush=True)
