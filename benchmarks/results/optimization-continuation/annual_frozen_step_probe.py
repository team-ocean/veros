"""Verify the selected high-defect native step on a fixed full-state ray."""
from copy import copy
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
root=Path(__file__).resolve().parent;sp=root/'annual-frozen-step-specification.json';spec=json.loads(sp.read_text());directory=root/'annual-frozen-step-gpu';directory.mkdir(exist_ok=False);started=time.perf_counter()
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
parent=json.loads(checked(spec['parent']).read_text());local=json.loads(checked(spec['localization']).read_text());assert local['status']=='measured';frame=next(x for x in local['snapshots'] if x['input_step']==250);checked(frame['arrays']);compat=json.loads(checked(spec['source_compatibility']).read_text())
for name,digest in parent['provenance']['source_sha256'].items():
 current=ref(name)['sha256']
 if current!=digest:
  assert name=='benchmarks/ad_demos/triage.py' and current==compat['current_allowed_sources'][name]
  assert any(x['archived_sha256']==digest and x['restored_AST_identical'] for x in compat['comparisons'])
config=dict(parent['config'],artifact_directory=str(directory));r=dict(status='running',stage='setup',producer=ref(__file__),specification=ref(sp),parent=spec['parent'],localization=spec['localization'],frame=frame,provenance=collect(config,source_directory=directory/'sources'),checks=[],cases=[],FD=[],ordinary_steps=0,tangent_steps=0,physical_change_adopted=False,noisy_fit_performed=False)
def save():
 r['seconds']=time.perf_counter()-started;(directory/'result.json').write_text(json.dumps(r,indent=2)+'\n')
def check(name,passed,detail):
 r['checks'].append(dict(name=name,passed=bool(passed),detail=detail));save();assert passed,name

def snapshot(label,carry):
 p=directory/(label+'.npz')
 with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
  def write(name,value):
   if value.dtype==jax.dtypes.float0:return
   with archive.open(name+'.npy','w',force_zip64=True) as stream:np.lib.format.write_array(stream,np.asarray(jax.device_put(value,device=jax.devices('gpu')[0],may_alias=False)),allow_pickle=False)
  for name,value in carry.variables.items():write(name,value)
  for diagnostic,variables in carry.diagnostics.items():
   for name,value in variables.items():write('diagnostic_'+diagnostic+'_'+name,value)
  write('carry_failure_code',carry.failure_code);write('carry_failed_iteration',carry.failed_iteration)
 assert sum(path.stat().st_size for path in directory.glob('*.npz'))<=1024*2**20
 return ref(p)

save()
try:
 ocean=ResearchOcean(dict(config,spinup_steps=0),CASES['calibration_trajectory'])
 with np.load(checked(parent['prepared_state'])) as a:ocean.initial=ocean.prepared.replace_variables(ocean.initial,**{name:jnp.asarray(a[name]) for name in a.files})
 provider=Response(ocean,jnp.array([8,9,4]),config).finite_provider();template,p0=provider.controls(jnp.zeros(3),0,0)
 def restore(label,tangent=False):
  result=jax.tree.map(lambda value:jnp.zeros_like(value) if jnp.issubdtype(value.dtype,jnp.floating) else np.zeros(value.shape,dtype=jax.dtypes.float0),template) if tangent else template
  with np.load(frame['arrays']['path']) as a:
   fields={name:jnp.asarray(a[label+'_'+name]) for name in result.variables.fields() if label+'_'+name in a.files};result=ocean.prepared.replace_variables(result,**fields)
   diagnostics={}
   for diagnostic,variables in result.diagnostics.items():
    variables=copy(variables)
    with variables.unlock():variables.update({name:jnp.asarray(a[label+'_diagnostic_'+diagnostic+'_'+name]) for name in variables.fields() if label+'_diagnostic_'+diagnostic+'_'+name in a.files})
    diagnostics[diagnostic]=variables
   flags={} if tangent else {name:jnp.asarray(a[label+'_carry_'+name]) for name in ('failure_code','failed_iteration')}
   result=result._replace(diagnostics=diagnostics,**flags);params={name:jnp.asarray(a[label+'_parameter_'+name]) for name in p0}
  return result,params
 baseline,pb=restore('baseline');plus,pp=restore('plus');minus,pm=restore('minus');direction,dp=restore('tangent',True)
 # Independent native prefix replay checks the complete selected input.
 r['stage']='prefix_replay';replay=template
 for _ in range(249):replay,_=ocean.prepared.step(replay,parameters=p0);ocean.prepared.check_status(replay);r['ordinary_steps']+=1
 replay_rows=[]
 for name,value in baseline.variables.items():replay_rows.append(dict(field=name,bitwise=bool(np.array_equal(np.asarray(value),np.asarray(getattr(replay.variables,name))))))
 check('all125 frozen input fields replay bitwise',len(replay_rows)==125 and all(x['bitwise'] for x in replay_rows),replay_rows)
 with np.load(checked(local['series'])) as a:original={name:a[name][249] for name in ('baseline','plus','minus','tangent')};marginal_chol=a['cholesky'][:60,:60]
 observe=provider.observe
 def ordinary(c,p,label):
  r['ordinary_steps']+=1;assert r['ordinary_steps']<=260
  final,_=ocean.prepared.step(c,parameters=p);ocean.prepared.check_status(final);value=np.asarray(observe(final));r['cases'].append(dict(label=label,arrays=snapshot(label,final),value=value.tolist()));save();return final,value
 r['stage']='selected_step_replay';base_final,base_values=ordinary(baseline,pb,'baseline')
 for c,p,label in ((plus,pp,'actual-plus'),(minus,pm,'actual-minus')):
  _,value=ordinary(c,p,label);expected=original[label.split('-')[1]];check(label+' observation replay bitwise',np.array_equal(value,expected),float(np.max(abs(value-expected))))
 check('baseline selected observation replay bitwise',np.array_equal(base_values,original['baseline']),float(np.max(abs(base_values-original['baseline']))))
 r['stage']='frozen_native_tangent';product=jax.jit(lambda c,p,dc,dp:jax.jvp(lambda x,params:ocean.prepared.step(x,parameters=params)[0],(c,p),(dc,dp)))
 primal,tangent=product(baseline,pb,direction,dp);r['tangent_steps']=1;tangent_values=np.asarray(jax.jvp(observe,(base_final,),(tangent,))[1]);r['tangent']=dict(arrays=snapshot('tangent',tangent),value=tangent_values.tolist())
 primal_rows=[dict(field=name,bitwise=bool(np.array_equal(np.asarray(value),np.asarray(getattr(base_final.variables,name))))) for name,value in primal.variables.items()]
 check('tangent context all125 primal fields bitwise',len(primal_rows)==125 and all(x['bitwise'] for x in primal_rows),primal_rows)
 check('selected composed tangent matches localized series',np.allclose(tangent_values,original['tangent'],rtol=1e-5,atol=1e-9),float(np.max(abs(tangent_values-original['tangent']))))
 def perturb(base,direction,amplitude):
  return jax.tree.map(lambda x,d:x+amplitude*d if jnp.issubdtype(x.dtype,jnp.floating) else x,base,direction)
 target=solve_triangular(marginal_chol,tangent_values[:60],lower=True);previous=None
 r['stage']='frozen_full_state_ray'
 for epsilon in spec['scales']:
  pfinal,pvalue=ordinary(perturb(baseline,direction,epsilon),perturb(pb,dp,epsilon),f'ray-plus-{epsilon}');mfinal,mvalue=ordinary(perturb(baseline,direction,-epsilon),perturb(pb,dp,-epsilon),f'ray-minus-{epsilon}')
  central=solve_triangular(marginal_chol,((pvalue-mvalue)/(2*epsilon))[:60],lower=True);error=np.linalg.norm((central-target).reshape(4,15),axis=1);norms=np.linalg.norm(target.reshape(4,15),axis=1);passes=error<=1e-8+2e-3*norms
  positive=solve_triangular(marginal_chol,(pvalue-base_values-epsilon*tangent_values)[:60],lower=True);negative=solve_triangular(marginal_chol,(mvalue-base_values+epsilon*tangent_values)[:60],lower=True);remainder=float(max(np.linalg.norm(positive),np.linalg.norm(negative)));order=None if previous is None or min(remainder,previous[1])<=1e-10 else float(np.log(previous[1]/remainder)/np.log(previous[0]/epsilon));previous=(epsilon,remainder)
  field_errors={}
  for name in spec['fields']:
   x=np.asarray(getattr(base_final.variables,name));d=np.asarray(getattr(tangent.variables,name));delta_plus=np.asarray(getattr(pfinal.variables,name))-x;delta_minus=np.asarray(getattr(mfinal.variables,name))-x
   rp,rm=delta_plus-epsilon*d,delta_minus+epsilon*d;location=np.unravel_index(np.argmax(np.maximum(abs(rp),abs(rm))),x.shape)
   field_errors[name]=dict(positive_remainder_max=float(np.max(abs(rp))),negative_remainder_max=float(np.max(abs(rm))),even_remainder_max=float(np.max(abs((rp+rm)/2))),odd_remainder_max=float(np.max(abs((rp-rm)/2))),maximum_location=[int(i) for i in location])
  r['FD'].append(dict(epsilon=epsilon,groups_pass=passes.tolist(),group_errors=error.tolist(),group_norms=norms.tolist(),profile_remainder=remainder,previous_scale_order=order,field_remainders=field_errors));save()
 r.update(status='measured',stage='complete',decision='Interpret frozen one-step full-state ray scaling separately from the original annual parameter curve. Verified local derivatives do not promote annual admission; use retained field locations and curvature/odd remainders to select the next mechanism test.')
except Exception as error:r.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:r['device_memory']=jax.devices('gpu')[0].memory_stats();save()
print(json.dumps(dict(status=r['status'],stage=r['stage'],seconds=r['seconds'])),flush=True)
