"""Bounded first 32 fine-timestep native coupled-rate responses."""
import hashlib,json,os,time,traceback
from pathlib import Path
os.environ['JAX_PLATFORMS']='cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import numpy as np
from native_finite_energy_policy_v1 import simulation
from native_finite_energy_coupled_policy_v3 import install
ROOT=Path(__file__).resolve().parent;SP=ROOT/'native-finite-energy-coupled-temporal-pilot-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=ROOT/'native-finite-energy-coupled-temporal-pilot-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();LD=np.longdouble
report=dict(status='running',stage='admission',native_steps=0,AD_calls=0,steps=[],production_sources_changed=False)
def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])==item,item['path'];return Path(item['path'])
def save():
 report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def snapshot(label,carry):
 path=OUT/(label+'.npz');assert not path.exists();values={name:np.asarray(value) for name,value in carry.variables.items()}
 for diagnostic,variables in carry.diagnostics.items():
  for name,value in variables.items():values['diagnostic_'+diagnostic+'_'+name]=np.asarray(value)
 for name in carry._fields:
  if name not in ('variables','diagnostics'):values['carry_'+name]=np.asarray(getattr(carry,name))
 np.savez_compressed(path,**values);assert sum(x.stat().st_size for x in OUT.glob('*.npz'))<=SPEC['budget']['maximum_saved_bytes'];return ref(path)
def physical(a,b,settings):
 t0,t1=int(a['tau']),int(b['tau']);dt=LD(settings['dt_tracer']);rho=LD(settings['rho_0']);grav=LD(settings['grav']);h=a['dzt'].astype(LD);d=a['dzw'].astype(LD);E=a['tke'][2:4,2:4,:,t0].astype(LD);new=b['tke'][2:4,2:4,:,t1].astype(LD)
 assert np.all(E>0) and np.all(new>=0) and np.max(abs(b['u']))==0 and np.max(abs(b['v']))==0
 k=b['kappaH'][2:4,2:4].astype(LD);nominal=(b['kappaM']/b['Prandtlnumber'])[2:4,2:4].astype(LD);f=k[...,:-1]/nominal[...,:-1];T=b['temp'][2:4,2:4,:,t1].astype(LD);S=b['salt'][2:4,2:4,:,t1].astype(LD)
 N=grav*LD(1024)/rho*(LD('0.000167')*np.diff(T,axis=-1)-LD('0.00078')*np.diff(S,axis=-1))/d[:-1];gamma=LD(settings['c_eps'])*b['sqrttke'][2:4,2:4].astype(LD)/b['mxl'][2:4,2:4].astype(LD);q=dt*(gamma[...,:-1]+nominal[...,:-1]*N/E[...,:-1]);phi=-np.expm1(-q)/q
 root_error=float(np.max(abs(f-phi)));assert np.all(N>=0) and np.all((f>0)&(f<1)) and root_error<=1e-10
 work=np.zeros_like(E);work[...,:-1]=dt*k[...,:-1]*N;heat=dt*b['tke_diss'][2:4,2:4].astype(LD);bank_error=float(np.max(abs(E-new-work-heat))/np.max(abs(E)));assert bank_error<=500*np.finfo(float).eps and np.min(work)>=0 and np.min(heat)>=0
 width=d.copy();width[-1]/=2;wv=rho*a['area_t'][2:4,2:4,None].astype(LD)*width*a['maskW'][2:4,2:4];work_j=np.sum(work*wv,dtype=LD);area=a['area_t'][2:4,2:4,None].astype(LD);dT=T-a['temp'][2:4,2:4,:,t0].astype(LD);dS=S-a['salt'][2:4,2:4,:,t0].astype(LD);pe=grav*LD(1024)*np.sum((-LD('0.000167')*dT+LD('0.00078')*dS)*h*a['zt'].astype(LD)*area,dtype=LD)
 assert abs(pe-work_j)<=LD(SPEC['PE_recovery_bound_J'])
 for name in ('temp','salt'):
  x=a[name][2:4,2:4,:,t0].astype(LD);y=b[name][2:4,2:4,:,t1].astype(LD);weight=area*h;assert abs(np.sum((y-x)*weight,dtype=LD))<=LD('1e-12')*(abs(np.sum(x*weight,dtype=LD))+1)
 return dict(root_maximum_error=root_error,bank_relative_error=bank_error,PE_work_error_J=float(abs(pe-work_j)),work_J=float(work_j),heat_J=float(np.sum(heat*wv,dtype=LD)),remaining_bank_J=float(np.sum(new*wv,dtype=LD)))
save()
try:
 derivatives=json.loads(checked(SPEC['derivative_verification']).read_text());assert derivatives['status']=='verified';primal=json.loads(checked(SPEC['primal_reference']).read_text());assert primal['status']=='measured';checked(SPEC['policy']);checked(SPEC['simulation_helper'])
 policy=install();assert policy['helper']==SPEC['policy'];report['policy']=policy
 model=simulation(dt_seconds=14.0625,prandtl=1.);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);carry=prepared.pack(model.state);settings=dict(model.state.settings.items());report['settings']={name:settings[name] for name in SPEC['recorded_settings']}
 first=snapshot('state-000',carry);report['initial']=first
 with np.load(checked(first),allow_pickle=False) as actual,np.load(checked(SPEC['original_initial']),allow_pickle=False) as old:
  check_names=[name for name in old.files if name in actual.files];assert set(check_names)==set(old.files) and all(np.array_equal(actual[name],old[name]) for name in check_names)
 report['stage']='pilot'
 for index in range(32):
  start=time.perf_counter();next_carry,_=prepared.step(carry);prepared.check_status(next_carry);elapsed=time.perf_counter()-start;report['native_steps']+=1;assert report['native_steps']<=32
  item=snapshot(f'state-{index+1:03}',next_carry)
  with np.load(checked(first),allow_pickle=False) as a,np.load(checked(item),allow_pickle=False) as b:
   assert float(b['time']-a['time'])==14.0625;details=physical(a,b,settings)
  report['steps'].append(dict(step=index+1,input=first,endpoint=item,seconds=elapsed,physical=details));carry=next_carry;first=item
  if (index+1)%4==0:save()
 report.update(status='measured',stage='complete',final_checkpoint=first,decision='Only 32 of 256 coarse fine-step responses are complete. Verify saved full carries and physical budgets, then assess measured cost before a separately specified common-hour refinement; no automatic continuation or temporal-adequacy claim.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_steps','seconds','error')}),flush=True)
