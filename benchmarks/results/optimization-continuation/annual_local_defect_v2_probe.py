"""Localize the annual tiny-pair remainder using full native tangent products."""
import gc,hashlib,json,os
from pathlib import Path
import time,traceback,zipfile
os.environ.update(JAX_PLATFORMS='cuda,cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION='0.65',XLA_FLAGS='--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1')
from benchmarks.ad_demos.baseline import configure
configure('gpu')
import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_triangular
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.finite_response import tangent_codec
root=Path(__file__).resolve().parent;sp=root/'annual-local-defect-v2-specification.json';spec=json.loads(sp.read_text());directory=root/'annual-local-defect-v2-gpu';directory.mkdir(exist_ok=False);started=time.perf_counter()
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
parent=json.loads(checked(spec['parent']).read_text());scales=json.loads(checked(spec['scales']).read_text());compat=json.loads(checked(spec['source_compatibility']).read_text())
for name,digest in parent['provenance']['source_sha256'].items():
 current=ref(name)['sha256']
 if current!=digest:
  assert name=='benchmarks/ad_demos/triage.py' and current==compat['current_allowed_sources'][name]
  assert any(x['archived_sha256']==digest and x['restored_AST_identical'] for x in compat['comparisons'])
config=dict(parent['config'],artifact_directory=str(directory));r=dict(status='running',stage='setup',producer=ref(__file__),specification=ref(sp),parent=spec['parent'],provenance=collect(config,source_directory=directory/'sources'),checks=[],samples=[],snapshots=[],ordinary_steps=0,tangent_products=0,physical_change_adopted=False,noisy_fit_performed=False)
def save():
 r['seconds']=time.perf_counter()-started;(directory/'result.json').write_text(json.dumps(r,indent=2)+'\n')
def arrays(label,**values):
 p=directory/(label+'.npz');np.savez_compressed(p,**values);return ref(p)
def check(name,passed,detail):
 r['checks'].append(dict(name=name,passed=bool(passed),detail=detail));save();assert passed,name

def snapshot(step,threshold,states,parameters):
 p=directory/f'input-step-{step}-threshold-{threshold}.npz';assert not p.exists();counts={}
 with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
  def write(name,value):
   if value.dtype==jax.dtypes.float0:return
   with archive.open(name+'.npy','w',force_zip64=True) as stream:np.lib.format.write_array(stream,np.asarray(jax.device_put(value,device=jax.devices('gpu')[0],may_alias=False)),allow_pickle=False)
  diagnostic_counts={}
  for label,carry in states.items():
   counts[label]=len(carry.variables.fields())
   for name,value in carry.variables.items():write(label+'_'+name,value)
   diagnostic_counts[label]={}
   for diagnostic,variables in carry.diagnostics.items():
    diagnostic_counts[label][diagnostic]=list(variables.fields())
    for name,value in variables.items():write(label+'_diagnostic_'+diagnostic+'_'+name,value)
   write(label+'_carry_failure_code',carry.failure_code);write(label+'_carry_failed_iteration',carry.failed_iteration)
  for label,params in parameters.items():
   for name,value in params.items():write(label+'_parameter_'+name,value)
 item=dict(input_step=step,profile_remainder_threshold=threshold,arrays=ref(p),variable_field_counts=counts,diagnostic_fields=diagnostic_counts)
 r['snapshots'].append(item);save();assert sum(Path(x['arrays']['path']).stat().st_size for x in r['snapshots'])<=512*2**20

save()
try:
 ocean=ResearchOcean(dict(config,spinup_steps=0),CASES['calibration_trajectory'])
 with np.load(checked(parent['prepared_state'])) as a:ocean.initial=ocean.prepared.replace_variables(ocean.initial,**{name:jnp.asarray(a[name]) for name in a.files})
 provider=Response(ocean,jnp.array([8,9,4]),config).finite_provider();point=jnp.zeros(3);epsilon=1e-6
 (baseline,pb),(dc,dp)=jax.jvp(lambda z:provider.controls(z,0,0),(point,),(jnp.asarray([0.,1.,0.]),))
 baseline,pb=provider.controls(point,0,0);plus,pp=provider.controls(jnp.asarray([0.,epsilon,0.]),0,0);minus,pm=provider.controls(jnp.asarray([0.,-epsilon,0.]),0,0)
 pack,unpack=tangent_codec(dc);packp,unpackp=tangent_codec(dp);template=dc;ptemplate=dp;numerical=ocean.prepared.step
 def difference(left,right,zero):
  return jax.tree.map(lambda a,b,z:a-b if jnp.issubdtype(b.dtype,jnp.floating) else z,left,right,zero)
 @jax.jit
 def products(c,p,columns,pcolumns):
  _,linearized=jax.linearize(lambda state,params:numerical(state,parameters=params)[0],c,p)
  return jax.lax.map(lambda pair:pack(linearized(unpack(pair[0]),unpackp(pair[1]))),(columns,pcolumns))
 fields=spec['fields']
 @jax.jit
 def metrics(b,p,m,t,lp,lm):
  rows=[]
  for name in fields:
   x=getattr(b.variables,name);a=getattr(p.variables,name)-x;z=getattr(m.variables,name)-x;d=getattr(t.variables,name)
   rows.append(jnp.stack((jnp.max(abs(a-epsilon*d)),jnp.max(abs(z+epsilon*d)),jnp.max(abs(a-getattr(lp.variables,name))),jnp.max(abs(z-getattr(lm.variables,name))),jnp.max(abs(a)),jnp.max(abs(z)))))
  return jnp.stack(rows)
 observe_tangent=jax.jit(lambda c,t:jax.jvp(provider.observe,(c,),(t,))[1])
 with np.load(checked(parent['linearization'])) as a:original_values,original_tangent,chol=a['values'],a['columns'][1],a['cholesky']
 sample=next(x for x in scales['derivative_samples'] if x['control']==1 and x['epsilon']==epsilon)
 with np.load(checked(sample['arrays'])) as a:original_plus,original_minus=a['plus'],a['minus']
 marginal_chol=chol[:60,:60];thresholds=list(spec['snapshot_thresholds']);record={name:[] for name in ('baseline','plus','minus','tangent','field_metrics','marginal_remainder','marginal_even','marginal_odd')};r['stage']='coupled_localization';save()
 for index in range(360):
  before=(baseline,plus,minus,dc)
  delta_plus=difference(plus,baseline,template);delta_minus=difference(minus,baseline,template);params_plus=difference(pp,pb,ptemplate);params_minus=difference(pm,pb,ptemplate)
  columns=jax.tree.map(lambda *values:jnp.stack(values),pack(dc),pack(delta_plus),pack(delta_minus));pcolumns=jax.tree.map(lambda *values:jnp.stack(values),packp(dp),packp(params_plus),packp(params_minus))
  result=products(baseline,pb,columns,pcolumns);next_dc,local_plus,local_minus=[unpack(jax.tree.map(lambda value:value[i],result)) for i in range(3)]
  baseline,_=numerical(baseline,parameters=pb);plus,_=numerical(plus,parameters=pp);minus,_=numerical(minus,parameters=pm)
  for carry in (baseline,plus,minus):ocean.prepared.check_status(carry)
  r['ordinary_steps']+=3;r['tangent_products']+=3;assert r['ordinary_steps']<=1080 and r['tangent_products']<=1080
  values=[np.asarray(provider.observe(c)) for c in (baseline,plus,minus)];tangent=np.asarray(observe_tangent(baseline,next_dc));field_values=np.asarray(metrics(baseline,plus,minus,next_dc,local_plus,local_minus));assert np.isfinite(field_values).all()
  positive=solve_triangular(marginal_chol,(values[1]-values[0]-epsilon*tangent)[:60],lower=True);negative=solve_triangular(marginal_chol,(values[2]-values[0]+epsilon*tangent)[:60],lower=True)
  remainder=float(max(np.linalg.norm(positive),np.linalg.norm(negative)));even=float(np.linalg.norm((positive+negative)/2));odd=float(np.linalg.norm((positive-negative)/2))
  for name,value in zip(('baseline','plus','minus','tangent'),[*values,tangent]):record[name].append(value)
  record['field_metrics'].append(field_values);record['marginal_remainder'].append(remainder);record['marginal_even'].append(even);record['marginal_odd'].append(odd)
  r['samples'].append(dict(relative_day=index+1,marginal_remainder=remainder,even=even,odd=odd,local_maxima_by_field={name:float(np.max(field_values[i,2:4])) for i,name in enumerate(fields)}))
  for threshold in list(thresholds):
   if remainder>=threshold:
    snapshot(index+1,threshold,dict(zip(('baseline','plus','minus','tangent'),before)),dict(baseline=pb,plus=pp,minus=pm,tangent=dp));thresholds.remove(threshold)
  dc=next_dc
  if (index+1)%30==0:save()
 payload={name:np.stack(values) for name,values in record.items()};r['series']=arrays('per-step-series',**payload,fields=np.asarray(fields),cholesky=chol)
 boundaries=np.asarray([119,239,359]);check('all original baseline boundary observations bitwise',np.array_equal(payload['baseline'][boundaries],original_values),float(np.max(abs(payload['baseline'][boundaries]-original_values))))
 check('all original perturbed boundary observations bitwise',np.array_equal(payload['plus'][boundaries],original_plus) and np.array_equal(payload['minus'][boundaries],original_minus),True)
 check('coupled global tangent matches original complete Jacobian',np.allclose(payload['tangent'][boundaries],original_tangent,rtol=1e-5,atol=1e-9),float(np.max(abs(payload['tangent'][boundaries]-original_tangent))))
 r.update(status='measured',stage='complete',decision='Use the time-resolved global and one-step local residuals plus complete input snapshots to distinguish propagated numerical errors from a localized update/active-set defect. No fit or original Taylor-gate promotion follows from internal identities.')
except Exception as error:r.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:r['device_memory']=jax.devices('gpu')[0].memory_stats();save()
print(json.dumps(dict(status=r['status'],stage=r['stage'],seconds=r['seconds'])),flush=True)
