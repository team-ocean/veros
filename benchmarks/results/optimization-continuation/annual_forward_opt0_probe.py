"""Discriminate ordinary compilation effects on the annual tiny-scale floor."""
import hashlib,json,os
from pathlib import Path
import time,traceback,gc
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
root=Path(__file__).resolve().parent
spec_path=root/'annual-forward-opt0-specification.json';spec=json.loads(spec_path.read_text())
directory=root/'annual-forward-opt0-gpu';directory.mkdir(exist_ok=False);started=time.perf_counter()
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
r=dict(status='running',stage='setup',producer=ref(__file__),specification=ref(spec_path),parent=spec['parent'],provenance=collect(config,source_directory=directory/'sources'),pressure_solves=[],checks=[],evaluations=[],FD=[],ordinary_calls=0,new_forward_steps=0,new_tangent_steps=0,physical_change_adopted=False,noisy_fit_performed=False)
def save():
 r['seconds']=time.perf_counter()-started;(directory/'result.json').write_text(json.dumps(r,indent=2)+'\n')
def arrays(label,**values):
 path=directory/(label+'.npz');assert not path.exists();np.savez_compressed(path,**values);return ref(path)
def check(name,condition,detail):
 r['checks'].append(dict(name=name,passed=bool(condition),detail=detail));save();assert condition,name
save()
try:
 ocean=ResearchOcean(dict(config,spinup_steps=0),CASES['calibration_trajectory'])
 with np.load(checked(parent['prepared_state'])) as a:
  for name in ('maskT','area_t','dzt','dzw','zt'):assert np.array_equal(np.asarray(getattr(ocean.initial.variables,name)),a[name])
  ocean.initial=ocean.prepared.replace_variables(ocean.initial,**{name:jnp.asarray(a[name]) for name in a.files})
 provider=Response(ocean,jnp.array([8,9,4]),config).finite_provider()
 assert provider.specifications()==[(0,0,(120,240,360))]
 with np.load(checked(parent['linearization'])) as a:old_values,old_columns,chol=a['values'],a['columns'],a['cholesky']
 def whiten(values):return solve_triangular(chol,np.asarray(values)[:,:60].reshape(-1),lower=True)
 def values(amplitude,label):
  r['stage']=label;r['ordinary_calls']+=1;assert r['ordinary_calls']<=6
  carry,parameters=provider.controls(jnp.asarray([0.,amplitude,0.]),0,0);observed=[];masks=[]
  for index in range(360):
   masks.append(np.packbits(np.asarray(carry.variables.Nsqr[...,carry.variables.tau]<0).reshape(-1)))
   carry,_=ocean.prepared.step(carry,parameters=parameters);ocean.prepared.check_status(carry)
   r['new_forward_steps']+=1;assert r['new_forward_steps']<=2160
   if index+1 in (120,240,360):observed.append(np.asarray(provider.observe(carry)));save()
  result=np.stack(observed);assert np.isfinite(result).all()
  r['evaluations'].append(dict(label=label,amplitude=amplitude,arrays=arrays(label,values=result,packed_convection_masks=np.stack(masks)),values=result.tolist()));save();return result,carry
 default,default_final=values(0.,'default-baseline')
 check('default original observations bitwise',np.array_equal(default,old_values),float(np.max(abs(default-old_values))))
 r['default_endpoint']=arrays('default-endpoint',**dict(default_final.variables.items()))
 ocean.prepared._compiled_step=jax.jit(jax.checkpoint(ocean.prepared._step) if ocean.prepared._checkpoint else ocean.prepared._step,compiler_options={'xla_backend_optimization_level':0})
 r['ordinary_compiler_options']={'xla_backend_optimization_level':0}
 jax.clear_caches();gc.collect()
 baseline,opt_final=values(0.,'opt0-baseline')
 r['opt0_endpoint']=arrays('opt0-endpoint',**dict(opt_final.variables.items()))
 replay=[]
 for name,value in default_final.variables.items():
  left,right=np.asarray(value),np.asarray(getattr(opt_final.variables,name))
  passed=np.allclose(left,right,rtol=1e-10,atol=1e-9) if np.issubdtype(left.dtype,np.floating) else np.array_equal(left,right)
  replay.append(dict(field=name,passed=bool(passed),bitwise=bool(np.array_equal(left,right))))
 r['native_baseline_replay']=replay
 check('ordinary opt0 baseline native replay',all(x['passed'] for x in replay),replay)
 check('ordinary opt0 baseline observations',np.allclose(baseline,old_values,rtol=1e-10,atol=1e-9),float(np.max(abs(baseline-old_values))))
 tangent=old_columns[1]
 r['linearization']=arrays('comparison-linearization',values=baseline,tangent=tangent,old_values=old_values,cholesky=chol)
 del default_final,opt_final
 target=whiten(tangent);previous=None
 for epsilon in spec['FD_scales']:
  plus,_=values(epsilon,f'opt0-plus-{epsilon}');minus,_=values(-epsilon,f'opt0-minus-{epsilon}')
  central=whiten((plus-minus)/(2*epsilon));errors=np.linalg.norm((central-target).reshape(12,15),axis=1);norms=np.linalg.norm(target.reshape(12,15),axis=1);passed=errors<=1e-8+2e-3*norms
  remainder=float(max(np.linalg.norm(whiten(plus-baseline)-epsilon*target),np.linalg.norm(whiten(minus-baseline)+epsilon*target)))
  order=None if previous is None or min(remainder,previous[1])<=1e-10 else float(np.log(previous[1]/remainder)/np.log(previous[0]/epsilon))
  r['FD'].append(dict(epsilon=epsilon,group_errors=errors.tolist(),group_norms=norms.tolist(),groups_pass=passed.tolist(),remainder_norm=remainder,previous_scale_order=order));previous=(epsilon,remainder);save()
 samples=r['FD'];resolved=all(all(row['groups_pass']) for row in samples) and ((samples[-1]['previous_scale_order'] is not None and samples[-1]['previous_scale_order']>=1.7) or max(row['remainder_norm'] for row in samples)<=1e-10)
 r.update(status='measured',stage='complete',comparison_with_original_product_passes=bool(resolved),decision='Assess ordinary backend optimization independently of pressure iteration. Products remain the original accepted Jacobian, so this comparison cannot alone validate a new numerical composition or promote annual admission. Preserve original failed scales and all pointwise differences.')
except Exception as error:r.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
 jax.effects_barrier();r['device_memory']=jax.devices('gpu')[0].memory_stats();save()
print(json.dumps(dict(status=r['status'],stage=r['stage'],seconds=r['seconds'])),flush=True)
