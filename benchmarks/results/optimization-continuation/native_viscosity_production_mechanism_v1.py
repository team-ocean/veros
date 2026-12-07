"""Native capped-moment mechanism with viscosity-following shear production."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import hashlib,json,time,traceback
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax,jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp
from native_capped_conditional_moments_v4 import integrate
B=Path(__file__).resolve().parent;SP=B/'native-viscosity-production-mechanism-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-viscosity-production-mechanism-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],cases=[],native_model_steps=0,native_primitive_calls=0,AD_calls=0,reference_ODE_integrations=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def array(label,**values):p=OUT/(label+'.npz');np.savez_compressed(p,**values);return ref(p)
try:
 checked(SPEC['producer']);checked(SPEC['primitive']);batch=load(SPEC['time_batch']);source_clock=load(SPEC['source_clock']);check(source_clock['saved_shear_production_clock_isolation_verified'] and source_clock['fraction_first_defect_accounted']>.99,'source-clock attribution prerequisite');r=(slice(2,-2),slice(2,-2));count=512;shape=(64,2,4);flatshape=(128,4);eps=L(np.finfo(float).eps);call=jax.jit(integrate,static_argnames=('max_trials',))
 for case in batch['cases']:
  raw=load(case['coarse'][0]['native']);a,b=read(raw['initial']),read(raw['endpoint']);s=raw['settings'];dt=s['dt_mom'];tau=int(a['tau']);u=.5*(a['u'][r][...,tau]+b['research_capped_stage_u'][r]);v=.5*(a['v'][r][...,tau]+b['research_capped_stage_v'][r]);du=np.diff(u,axis=-1)/a['dzw'][:-1];dv=np.diff(v,axis=-1)/a['dzw'][:-1];vmask=np.ones(shape);vmask[:,-1]=0
  def production(k):
   ku=.5*(k+np.roll(k,-1,axis=0));kv=np.zeros_like(k);kv[:,:-1]=.5*(k[:,:-1]+k[:,1:]);su=np.concatenate((ku[...,:-1]*du**2,np.zeros((64,2,1))),axis=-1);sv=np.concatenate((kv[...,:-1]*dv**2,np.zeros((64,2,1))),axis=-1)*vmask;south=np.concatenate((np.zeros((64,1,4)),sv[:,:-1]),axis=1);return .5*(su+np.roll(su,1,axis=0)+sv+south)
  matrix=np.stack([production(row.reshape(shape)).ravel() for row in np.eye(count)],axis=-1);k=b['kappaM'][r];physical=b['K_diss_v'][r];mapped=(matrix@k.ravel()).reshape(shape);check(np.all(matrix>=0) and np.all(matrix[3::4]==0),'nonnegative production operator and zero surface source');check(np.max(abs(mapped-physical))<=500*float(eps)*np.max(abs(physical)),'independent face operator reproduces stored midpoint production');check(np.all(matrix@np.zeros(count)==0),'no production from zero viscosity')
  energy=a['tke'][r][...,tau];q=b['research_capped_transport'];nmid=b['research_capped_nmid'][r];limits=np.array([40.,100.,160.,80.]);parameters=np.array([s['c_k'],s['c_eps'],s['mxl_min'],s['kappaM_max'],float(s['enable_tke_positive_diffusion'])]);report['native_primitive_calls']+=1;save();native=call(*map(jnp.asarray,(energy,matrix,q,nmid,limits,parameters,np.array(dt))),max_trials=512);jax.block_until_ready(native);native={n:np.asarray(v) for n,v in native.items()};check(native['status']==0 and native['time']==dt and native['minimum_stage_energy']>=0 and all(np.isfinite(v).all() for v in native.values()),'finite positive native viscosity-source moments');workn=nmid.copy();workn[...,-1]=0;width=a['dzw'].astype(L).copy();width[-1]/=2;volume=a['area_t'][r][...,None].astype(L)*width;references={}
  for method in ('RK45','DOP853'):
   def rhs(t,y):
    e=y[:count].reshape(shape)
    if np.any(e<0):raise ValueError('negative energy in independent viscosity-source integration')
    root=np.sqrt(e);length=np.maximum(s['mxl_min'],np.minimum(np.sqrt(2*e/nmid),limits));viscosity=np.minimum(s['kappaM_max'],s['c_k']*length*root);damping=s['c_eps']*root/length
    if s['enable_tke_positive_diffusion']:damping=np.maximum(damping,s['c_eps']*np.sqrt(nmid/2))
    heat=damping*e;change=(q@e.ravel()+matrix@viscosity.ravel()).reshape(shape)-viscosity*workn-heat;return np.r_[change.ravel(),e.ravel(),viscosity.ravel(),heat.ravel()]
   report['reference_ODE_integrations']+=1;save();sol=solve_ivp(rhs,(0,dt),np.r_[energy.ravel(),np.zeros(3*count)],method=method,rtol=1e-13,atol=1e-17,max_step=dt/128);check(sol.success and np.min(sol.y[:count])>=0,'independent positive capped viscosity-source path');values={name:sol.y[i*count:(i+1)*count,-1].reshape(shape)/(1 if i==0 else dt) for i,name in enumerate(('endpoint','mean_energy','mean_viscosity','mean_heat'))};check(all(np.allclose(native[n],values[n],rtol=1e-11,atol=1e-16) for n in values),'original native versus independent moment precision');references[method]=values
  mean=native['mean_energy'].astype(L);mean_k=native['mean_viscosity'].astype(L);mean_heat=native['mean_heat'].astype(L);source=(matrix.astype(L)@mean_k.ravel()).reshape(shape);balance=energy.astype(L)+L(dt)*source+(L(dt)*q.astype(L)@mean.ravel()).reshape(shape)-native['endpoint'].astype(L)-L(dt)*mean_k*workn.astype(L)-L(dt)*mean_heat;scale=np.max(energy.astype(L)+L(dt)*source+np.maximum((L(dt)*q.astype(L)@mean.ravel()).reshape(shape),0));ratio=float(np.max(abs(balance))/(500*eps*scale));check(ratio<=1,'original local integrated energy identity with source from mean viscosity');native_work=L(s['rho_0'])*L(dt)*np.sum(mean_k*workn.astype(L)*volume)
  for values in references.values():check(abs(native_work-L(s['rho_0'])*L(dt)*np.sum(values['mean_viscosity'].astype(L)*workn.astype(L)*volume))<=L('.01'),'original .01Jindependent physical work precision')
  result=dict(control=case['control'],native_moments=array(str(case['control'])+'-native',**native),production_operator=array(str(case['control'])+'-production-operator',matrix=matrix),native_work_J=float(native_work),local_energy_error_to_bound=ratio,mean_viscosity_shift_fraction=float(np.max(abs(native['mean_viscosity']-k)/np.maximum(k,1e-30))),mean_source_difference_from_old_CN=float(np.max(abs(source-physical.astype(L)))),physical_CN_recoupling_required=True);report['cases'].append(result);save()
 check(report['native_primitive_calls']==2 and report['reference_ODE_integrations']==4,'bounded two native primitives and four independent paths');report.update(status='verified',native_viscosity_production_moment_mechanism_verified=True,scope='Two actual saved first-interval inputs at original circulation controls, with fixed coarse CNmidpoint shear,transport and stratification. Shear production is a nonnegative linear operator on instantaneous capped viscosity. Integrated production is exactly that operator on integrated viscosity, so a later mean-viscosity root can match physical midpoint friction work without recharge or coefficient division. Native capped moments match independent RK45/DOP853 and original local energy/.01Jwork bounds. CNvelocity,background,tracer and constitutive mean coefficients have not been recoupled; this is not a validated changed native model or time repair. No new derivative or adoption claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','native_viscosity_production_moment_mechanism_verified','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
