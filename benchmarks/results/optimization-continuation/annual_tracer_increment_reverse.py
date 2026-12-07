"""Test tracer increment arithmetic on the unchanged annual response."""
import hashlib,json,os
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
from tracer_increment_override_v2 import install
root=Path(__file__).resolve().parent
spec_path=root/'annual-tracer-increment-reverse-specification.json';spec=json.loads(spec_path.read_text())
directory=root/'annual-tracer-increment-reverse-gpu';directory.mkdir(exist_ok=False);started=time.perf_counter()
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
 controls=json.loads(checked(spec['controls_parent']).read_text());assert controls['status']=='measured' and controls['all_three_control_forward_admission'];assert controls['increment_override']['helper']==r['increment_override']['helper']
 with np.load(checked(controls['linearization'])) as a:baseline,columns,chol=a['values'],a['columns'],a['cholesky']
 with np.load(checked(parent['linearization'])) as a:seed=a['seed']
 r['controls_parent']=spec['controls_parent'];r['seed']=arrays('observation-seed',seed=seed);r['ordinary_boundaries']=[];r['native_window_audits']=[]
 def payload(label,carry,parameters=None):
  path=directory/(label+'.npz');floating=0
  with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
   def write(name,value):
    if value.dtype==jax.dtypes.float0:return
    with archive.open(name+'.npy','w',force_zip64=True) as stream:np.lib.format.write_array(stream,np.asarray(value),allow_pickle=False)
   for name,value in carry.variables.items():write('variable__'+name,value);floating+=int(jnp.issubdtype(value.dtype,jnp.floating))
   for diagnostic,variables in carry.diagnostics.items():
    for name,value in variables.items():write('diagnostic__'+diagnostic+'__'+name,value)
   write('carry__failure_code',carry.failure_code);write('carry__failed_iteration',carry.failed_iteration)
   if parameters:
    for name,value in parameters.items():write('parameter__'+name,value)
  assert sum(x.stat().st_size for x in directory.glob('*.npz'))<=512*2**20
  return ref(path),floating
 original_advance=ocean.prepared.advance
 def audited_advance(carry,*args,**kwargs):
  final,values=original_advance(carry,*args,**kwargs)
  if len(r['ordinary_boundaries'])<3:
   assert kwargs.get('n_steps')==120;index=len(r['ordinary_boundaries']);point=np.asarray(provider.observe(final));check('ordinary native boundary matches reused candidate'+str(index),np.array_equal(point,baseline[index]),float(np.max(abs(point-baseline[index]))));saved,_=payload('ordinary-boundary-'+str(index),final);r['ordinary_boundaries'].append(dict(index=index,iteration=int(final.variables.itt),time_seconds=float(final.variables.time),arrays=saved));r['new_forward_steps']+=120;save()
  return final,values
 ocean.prepared.advance=audited_advance
 original_value_grad=provider.driver.value_and_grad
 def audited_value_grad(*args,**kwargs):
  result=original_value_grad(*args,**kwargs);expected=next(x for x in r['ordinary_boundaries'] if x['iteration']==int(result.final.variables.itt));matches=[]
  replay,_=payload('replay-boundary-'+str(expected['index']),result.final);gradient,nfloating=payload('gradient-boundary-'+str(expected['index']),result.gradient,result.parameter_gradient);terminal_seed,_=payload('terminal-seed-'+str(expected['index']),kwargs['terminal_cotangent'])
  with np.load(checked(expected['arrays'])) as a,np.load(checked(replay)) as b:
   assert set(a.files)==set(b.files)
   for name in a.files:matches.append(dict(field=name,bitwise=bool(np.array_equal(a[name],b[name]))))
  with np.load(checked(gradient)) as a:
   finite=all(np.isfinite(a[name]).all() for name in a.files)
  item=dict(boundary=expected['index'],ordinary=expected['arrays'],replay=replay,gradient=gradient,terminal_seed=terminal_seed,all_payload_fields_bitwise=bool(all(x['bitwise'] for x in matches)),payload_fields=len(matches),differentiated_floating_model_fields=nfloating,all_saved_gradients_finite=bool(finite),field_comparisons=matches)
  r['native_window_audits'].append(item);save();check('native window primal and full gradient'+str(expected['index']),item['all_payload_fields_bitwise'] and finite,item)
  return result
 provider.driver.value_and_grad=audited_value_grad
 r['stage']='native-annual-adjoint';save();adjoint=np.asarray(provider.vjp(jnp.zeros(3),jnp.asarray(seed)));target=np.einsum('cto,to->c',columns,seed)
 r['checkpoint_statistics']=provider.statistics
 r['checkpoint_forward_steps']=sum(x['forward_steps'] for x in provider.statistics);r['checkpoint_recomputed_steps']=sum(x['recomputed_steps'] for x in provider.statistics);r['native_reverse_steps']=sum(x['reverse_steps'] for x in provider.statistics);r['new_forward_steps']+=r['checkpoint_forward_steps']+r['checkpoint_recomputed_steps']
 check('all3 native checkpoint windows and payload audits',len(provider.statistics)==len(r['native_window_audits'])==3 and all(x['ram_storage_platform']=='gpu' and x['reverse_compiler_options']=={'xla_backend_optimization_level':0} and x['checkpoint_observation_discrepancy']==0 for x in provider.statistics),provider.statistics)
 check('complete native annual JVP/VJP at unchanged criterion',np.allclose(adjoint,target,rtol=1e-5,atol=1e-9),dict(adjoint=adjoint.tolist(),fresh_Jacobian_pullback=target.tolist(),difference=(adjoint-target).tolist()))
 r['comparison']=arrays('native-annual-transpose',adjoint=adjoint,target=target,columns=columns,values=baseline,seed=seed,cholesky=chol)
 r.update(status='measured',stage='native_reverse_complete',annual_transpose_gate_passed=True,production_sources_changed=False,noisy_fit_performed=False,decision='The candidate passes this complete three-control annual native reverse with all three checkpoint payloads bitwise and all saved floating gradients finite. Production adoption still needs affected kernel/partial-cell/native regression checks and an exact source-equivalence record. Scientific noisy inference still requires its original fitted-point and independent predictive gates.')

except Exception as error:r.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
 jax.effects_barrier();r['device_memory']=jax.devices('gpu')[0].memory_stats();save()
print(json.dumps(dict(status=r['status'],stage=r['stage'],seconds=r['seconds'])),flush=True)
