"""Test tracer increment arithmetic on the unchanged annual response."""
import hashlib,json,os
from pathlib import Path
import time,traceback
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
from tracer_increment_override_v2 import install
root=Path(__file__).resolve().parent
spec_path=root/'annual-tracer-increment-controls-specification.json';spec=json.loads(spec_path.read_text())
directory=root/'annual-tracer-increment-controls-gpu';directory.mkdir(exist_ok=False);started=time.perf_counter()
def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
parent=json.loads(checked(spec['parent']).read_text());compat=json.loads(checked(spec['source_compatibility']).read_text())
for name,digest in parent['provenance']['source_sha256'].items():
 actual=ref(name)['sha256']
 if actual!=digest:
  assert name=='benchmarks/ad_demos/triage.py' and actual==compat['current_allowed_sources'][name]
  assert any(row['archived_sha256']==digest and row['restored_AST_identical'] for row in compat['comparisons'])
config=dict(parent['config'],artifact_directory=str(directory))
r=dict(status='running',stage='setup',producer=ref(__file__),specification=ref(spec_path),parent=spec['parent'],provenance=collect(config,source_directory=directory/'sources'),checks=[],evaluations=[],FD=[],ordinary_calls=0,new_forward_steps=0,new_tangent_steps=0,physical_change_adopted=False,noisy_fit_performed=False)
def save():
 r['seconds']=time.perf_counter()-started;(directory/'result.json').write_text(json.dumps(r,indent=2)+'\n')
def arrays(label,**values):
 path=directory/(label+'.npz');assert not path.exists();np.savez_compressed(path,**values);return ref(path)
def check(name,condition,detail):
 r['checks'].append(dict(name=name,passed=bool(condition),detail=detail));save();assert condition,name
save()
try:
 r['increment_override']=install(directory)
 candidate_parent=json.loads(checked(spec['candidate_parent']).read_text());assert r['increment_override']['helper']==candidate_parent['increment_override']['helper'];r['candidate_parent']=spec['candidate_parent']
 ocean=ResearchOcean(dict(config,spinup_steps=0),CASES['calibration_trajectory'])
 with np.load(checked(parent['prepared_state'])) as a:
  for name in ('maskT','area_t','dzt','dzw','zt'):assert np.array_equal(np.asarray(getattr(ocean.initial.variables,name)),a[name])
  ocean.initial=ocean.prepared.replace_variables(ocean.initial,**{name:jnp.asarray(a[name]) for name in a.files})
 provider=Response(ocean,jnp.array([8,9,4]),config).finite_provider()
 local=json.loads(checked(spec['localization']).read_text());frame=next(x for x in local['snapshots'] if x['input_step']==1);initial,params=provider.controls(jnp.zeros(3),0,0);matches=[]
 with np.load(checked(frame['arrays'])) as a:
  for name,value in initial.variables.items():matches.append(np.array_equal(np.asarray(value),a['baseline_'+name]))
  for diagnostic,variables in initial.diagnostics.items():
   for name,value in variables.items():matches.append(np.array_equal(np.asarray(value),a['baseline_diagnostic_'+diagnostic+'_'+name]))
  for name,value in params.items():matches.append(np.array_equal(np.asarray(value),a['baseline_parameter_'+name]))
  assert int(initial.failure_code)==int(a['baseline_carry_failure_code']) and int(initial.failed_iteration)==int(a['baseline_carry_failed_iteration'])
 check('all original inputs including diagnostics and parameters bitwise',all(matches),dict(compared_fields=len(matches),model_fields=len(initial.variables.fields())))
 assert provider.specifications()==[(0,0,(120,240,360))]
 with np.load(checked(parent['linearization'])) as a:old_values,old_columns,chol=a['values'],a['columns'],a['cholesky']
 def whiten(values):return solve_triangular(chol,np.asarray(values)[:,:60].reshape(-1),lower=True)
 with np.load(checked(candidate_parent['linearization'])) as a:baseline=a['values'];vertical=a['tangent'];chol=a['cholesky']
 columns={1:vertical};r['derivative_samples']=[];r['finite_changes']=[];r['new_tangent_steps']=0
 def values(point,label):
  r['stage']=label;r['ordinary_calls']+=1;assert r['ordinary_calls']<=18;save()
  carry,parameters=provider.controls(jnp.asarray(point),0,0);observed=[]
  for index in range(360):
   carry,_=ocean.prepared.step(carry,parameters=parameters);ocean.prepared.check_status(carry);r['new_forward_steps']+=1;assert r['new_forward_steps']<=7200
   if index+1 in (120,240,360):observed.append(np.asarray(provider.observe(carry)))
  result=np.stack(observed);assert np.isfinite(result).all();r['evaluations'].append(dict(label=label,controls=np.asarray(point).tolist(),arrays=arrays(label,values=result,controls=np.asarray(point))));save();return result
 for control in (0,2):
  r['stage']='control-'+str(control)+'-native-JVP';save();primal,tangent=provider.jvp(jnp.zeros(3),jnp.eye(3)[control]);primal,tangent=np.asarray(primal),np.asarray(tangent);r['new_tangent_steps']+=360;r['new_forward_steps']+=360
  check('candidate complete annual primal bitwise for control'+str(control),np.array_equal(primal,baseline),float(np.max(abs(primal-baseline))))
  columns[control]=tangent;r.setdefault('products',[]).append(dict(control=control,arrays=arrays('JVP-'+str(control),values=primal,tangent=tangent)))
  target=whiten(tangent);previous=None;resolved=False
  for epsilon in spec['FD_scales']:
   direction=np.eye(3)[control]*epsilon;plus=values(direction,f'control-{control}-plus-{epsilon}');minus=values(-direction,f'control-{control}-minus-{epsilon}');central=whiten((plus-minus)/(2*epsilon));error=np.linalg.norm((central-target).reshape(12,15),axis=1);norm=np.linalg.norm(target.reshape(12,15),axis=1);passes=error<=1e-8+2e-3*norm
   rp=whiten(plus-baseline)-epsilon*target;rm=whiten(minus-baseline)+epsilon*target;remainder=float(max(np.linalg.norm(rp),np.linalg.norm(rm)));order=None if previous is None or min(remainder,previous[1])<=1e-10 else float(np.log(previous[1]/remainder)/np.log(previous[0]/epsilon));resolved=previous is not None and bool(passes.all()) and previous[2] and ((order is not None and order>=1.7) or max(remainder,previous[1])<=1e-10)
   r['derivative_samples'].append(dict(control=control,epsilon=epsilon,groups_pass=passes.tolist(),group_errors=error.tolist(),group_norms=norm.tolist(),remainder_norm=remainder,previous_scale_order=order,two_adjacent_scales_resolved=bool(resolved)));previous=(epsilon,remainder,bool(passes.all()));save()
   if resolved:break
  check('control'+str(control)+' original adjacent-scale profile/Taylor gate',resolved,[x for x in r['derivative_samples'] if x['control']==control])
 complete_columns=np.stack([columns[i] for i in range(3)]);r['linearization']=arrays('complete-three-control-linearization',values=baseline,columns=complete_columns,cholesky=chol)
 inference=json.loads(checked(spec['inference_specification']).read_text())
 for control,amplitude in enumerate(inference['inference']['prior_standard_deviations']):
  for sign in (-1,1):
   point=np.eye(3)[control]*sign*amplitude;changed=values(point,f'prior-{control}-{sign}');predicted=whiten(np.einsum('c,cto->to',point,complete_columns));achieved=whiten(changed-baseline);error=float(np.linalg.norm(achieved-predicted)/np.sqrt(180));row=dict(controls=point.tolist(),prediction_error_noise_RMS=error,achieved_noise_RMS=float(np.linalg.norm(achieved)/np.sqrt(180)),passed=bool(error<=.25));r['finite_changes'].append(row);save();check('unchanged prior amplitude useful change '+str(control)+' '+str(sign),row['passed'],row)
 r.update(status='measured',stage='remaining_controls_and_priors_complete',all_three_control_forward_admission=True,noisy_fit_performed=False,decision='The increment formulation passes the selected remaining forward controls and unchanged-prior useful-change gates. Native annual reverse/checkpoint acceptance remains required before production adoption or noisy inference. All original failures and case identities remain unchanged.')

except Exception as error:r.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
 jax.effects_barrier();r['device_memory']=jax.devices('gpu')[0].memory_stats();save()
print(json.dumps(dict(status=r['status'],stage=r['stage'],seconds=r['seconds'])),flush=True)
