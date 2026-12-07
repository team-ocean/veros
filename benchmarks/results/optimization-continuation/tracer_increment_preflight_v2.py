"""Actual native tracer kernels against independent conservative column systems."""
from copy import copy
import hashlib,json,os,time,traceback
from pathlib import Path
os.environ.update(JAX_PLATFORMS='cpu')
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from tracer_increment_override_v2 import install
ROOT=Path(__file__).resolve().parent;SP=ROOT/'tracer-increment-preflight-v2-specification.json';SPEC=json.loads(SP.read_text());OUT=ROOT/'tracer-increment-preflight-v2-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter()
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(x):
 assert ref(x['path'])['sha256']==x['sha256'];return Path(x['path'])
parent=json.loads(checked(SPEC['parent']).read_text());local=json.loads(checked(SPEC['localization']).read_text());frame=next(x for x in local['snapshots'] if x['input_step']==250);compat=json.loads(checked(SPEC['compatibility']).read_text())
for name,digest in parent['provenance']['source_sha256'].items():
 actual=ref(name)['sha256']
 if actual!=digest:assert name=='benchmarks/ad_demos/triage.py' and actual==compat['current_allowed_sources'][name]
R=dict(status='running',stage='setup',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],frame=frame,provenance=collect(dict(parent['config'],device='cpu'),source_directory=OUT/'sources'),cases=[],checks=[],native_kernel_calls=0,new_ocean_steps=0,production_source_changed=False)
def save():
 R['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(R,indent=2)+'\n')
def check(name,passed,detail):
 R['checks'].append(dict(name=name,passed=bool(passed),detail=detail));save();assert passed,name
def arrays(label,**kwargs):
 p=OUT/(label+'.npz');np.savez_compressed(p,**kwargs);return ref(p)
# Independently construct the no-flux finite-volume equation and solve its
# diagonally dominant columns in extended arithmetic. No native utilities used.
def column_system(old,kappa,h,distance,wet,forcing,dt,dtype):
 old=np.asarray(old,dtype=dtype);h=np.asarray(h,dtype=dtype);kappa=np.asarray(kappa,dtype=dtype);distance=np.asarray(distance,dtype=dtype)
 pair=wet[...,:-1]&wet[...,1:];delta=np.zeros_like(old);delta[...,:-1]=(dtype(dt)/distance[:-1])*kappa[...,:-1]*pair
 lo=np.zeros_like(old);hi=np.zeros_like(old);lo[...,1:]=-delta[...,:-1]/h[...,1:];hi[...,:-1]=-delta[...,:-1]/h[...,:-1]
 diag=np.ones_like(old);diag[...,1:]=1+(delta[...,1:]+delta[...,:-1])/h[...,1:];diag[...,0]=1+delta[...,0]/h[...,0]
 # Native bottom-edge rows remove the lower coupling, including masked cells.
 edge=wet&~np.pad(wet[...,:-1],((0,0),(0,0),(1,0)))
 lo=np.where(edge,0,lo);diag=np.where(edge,1+delta/h,diag);diag=np.where(wet,diag,1);lo=np.where(wet,lo,0);hi=np.where(wet,hi,0)
 rhs=np.where(wet,old,0).copy();rhs[...,-1]+=dtype(dt)*np.asarray(forcing,dtype=dtype)/h[...,-1]*wet[...,-1]
 cp=np.zeros_like(old);dp=np.zeros_like(old)
 for k in range(old.shape[-1]):
  denominator=diag[...,k]-(lo[...,k]*cp[...,k-1] if k else 0);cp[...,k]=hi[...,k]/denominator;dp[...,k]=(rhs[...,k]-(lo[...,k]*dp[...,k-1] if k else 0))/denominator
 solution=dp.copy()
 for k in range(old.shape[-1]-2,-1,-1):solution[...,k]-=cp[...,k]*solution[...,k+1]
 solution=np.where(wet,solution,old)
 return solution,(lo,diag,hi,rhs)
def residual(value,matrix,wet):
 lo,diag,hi,rhs=[np.asarray(x,dtype=np.longdouble) for x in matrix];v=np.asarray(value,dtype=np.longdouble);res=diag*v-rhs;res[...,1:]+=lo[...,1:]*v[...,:-1];res[...,:-1]+=hi[...,:-1]*v[...,1:];return np.where(wet,res,0)
save()
try:
 ocean=ResearchOcean(dict(parent['config'],device='cpu',spinup_steps=0),CASES['calibration_trajectory']);carry=ocean.initial
 with np.load(checked(frame['arrays'])) as a:carry=ocean.prepared.replace_variables(carry,**{name:jnp.asarray(a['baseline_'+name]) for name in carry.variables.fields()})
 state=ocean.prepared._make_state(carry.variables);vs=state.variables;tau=int(vs.taup1);h=np.broadcast_to(np.asarray(vs.dzt),np.asarray(vs.maskT[2:-2,2:-2]).shape).copy();distance=np.asarray(vs.dzw);wet=np.asarray(vs.maskT[2:-2,2:-2]).astype(bool);dt=float(state.settings.dt_tracer);shape=vs.temp.shape
 from veros.core import thermodynamics
 import importlib
 redi_module=importlib.import_module('veros.core.isoneutral.diffusion');original={'redi':redi_module._calc_implicit_part,'vertical':thermodynamics.vertmix_tempsalt}
 prepared_cases=[]
 z=np.arange(shape[2],dtype=float)[None,None,:,None];x=np.arange(shape[0],dtype=float)[:,None,None,None];y=np.arange(shape[1],dtype=float)[None,:,None,None]
 for label in ('constant','near_constant','gradient_forced'):
  t=np.broadcast_to(np.full(shape,10.),shape).copy();s=np.full(shape,35.)
  if label=='near_constant':t+=1e-9*(np.sin(.2*x)+np.cos(.3*y)+z);s+=7e-10*(np.cos(.2*x)-np.sin(.3*y)+z)
  if label=='gradient_forced':t+=.002*np.asarray(vs.zt)[None,None,:,None]+1e-4*np.sin(.2*x);s+=.0001*np.asarray(vs.zt)[None,None,:,None]+1e-5*np.cos(.3*y)
  t*=np.asarray(vs.maskT)[...,None];s*=np.asarray(vs.maskT)[...,None];ft=np.zeros(vs.forc_temp_surface.shape);fs=np.zeros_like(ft)
  if label=='gradient_forced':ft=1e-8*np.asarray(vs.maskT)[...,-1];fs=-2e-9*np.asarray(vs.maskT)[...,-1]
  c=ocean.prepared.replace_variables(carry,temp=jnp.asarray(t),salt=jnp.asarray(s),forc_temp_surface=jnp.asarray(ft),forc_salt_surface=jnp.asarray(fs));prepared_cases.append((label,c,t,s,ft,fs))
 def evaluate(function,c,kind):
  st=ocean.prepared._make_state(c.variables);R['native_kernel_calls']+=1;assert R['native_kernel_calls']<=32
  if kind=='vertical':out=function(st);return {'temp':np.asarray(out.temp)[2:-2,2:-2,:,tau],'salt':np.asarray(out.salt)[2:-2,2:-2,:,tau]}
  R['native_kernel_calls']+=1;return {'temp':np.asarray(function(st,c.variables.temp)),'salt':np.asarray(function(st,c.variables.salt))}
 native={}
 for label,c,*_ in prepared_cases:
  for kind in ('redi','vertical'):R['stage']='original-'+label+'-'+kind;native[label,kind]=evaluate(original[kind],c,kind);save()
 R['override']=install(OUT);candidate={'redi':redi_module._calc_implicit_part,'vertical':thermodynamics.vertmix_tempsalt}
 rows=[]
 for label,c,t,s,ft,fs in prepared_cases:
  for kind in ('redi','vertical'):
   R['stage']='candidate-'+label+'-'+kind;actual=evaluate(candidate[kind],c,kind);kappa=np.asarray(getattr(c.variables,'K_33' if kind=='redi' else 'kappaH'))[2:-2,2:-2];payload={};metrics={}
   for name,old,forcing in (('temp',t,ft),('salt',s,fs)):
    old=old[2:-2,2:-2,:,tau];forcing=forcing[2:-2,2:-2] if kind=='vertical' else np.zeros(wet.shape[:2]);reference,logical=column_system(old,kappa,h,distance,wet,forcing,dt,np.longdouble);_,rounded=column_system(old,kappa,h,distance,wet,forcing,dt,np.float64)
    raw=native[label,kind][name];new=actual[name];error_original=(raw.astype(np.longdouble)-reference)[wet];error_new=(new.astype(np.longdouble)-reference)[wet]
    mo=dict(original_max_error=float(np.max(abs(error_original))),candidate_max_error=float(np.max(abs(error_new))),original_RMS_error=float(np.sqrt(np.mean(error_original**2))),candidate_RMS_error=float(np.sqrt(np.mean(error_new**2))),original_logical_residual=float(np.max(abs(residual(raw,logical,wet)))),candidate_logical_residual=float(np.max(abs(residual(new,logical,wet)))),original_reconstructed_rounded_matrix_residual=float(np.max(abs(residual(raw,rounded,wet)))),candidate_reconstructed_rounded_matrix_residual=float(np.max(abs(residual(new,rounded,wet)))),dry_values_preserved=bool(np.array_equal(new[~wet],old[~wet])))
    payload.update({name+'_old':old,name+'_original':raw,name+'_candidate':new,name+'_reference':reference,name+'_surface':forcing})
    if label=='constant':mo['candidate_constants_bitwise']=bool(np.array_equal(new,old));check('exact constant '+kind+' '+name,mo['candidate_constants_bitwise'],mo)
    check('logical reference error and dry fallback '+label+' '+kind+' '+name,mo['candidate_max_error']<=max(1e-13,2*mo['original_max_error']) and mo['dry_values_preserved'],mo)
    metrics[name]=mo
   item=dict(label=label,kind=kind,metrics=metrics,arrays=arrays(label+'-'+kind,**payload,wet=wet,thickness=h,distance=distance,kappa=kappa,dt=np.array(dt)));rows.append(item);R['cases']=rows;save()
 near=[metric for row in rows if row['label']=='near_constant' for metric in row['metrics'].values()];improved=all(x['candidate_RMS_error']<=x['original_RMS_error']/2 for x in near)
 R.update(status='measured',stage='complete',precision_admission=bool(improved),decision='Admit a separately specified full annual comparison only if all constants are exact and every near-constant T/S kernel RMS error improves at least2x. The independent logical conservative system and reconstructed rounded-matrix residuals describe distinct arithmetic. No production source or original failure is promoted.')
except Exception as error:R.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:save()
print(json.dumps(dict(status=R['status'],stage=R['stage'],seconds=R['seconds'])),flush=True)
