"""Test salinity-centered advection with the admitted tracer increment candidate."""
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
from tracer_advection_centering_salt_override_v1 import install as install_salt
root=Path(__file__).resolve().parent
spec_path=root/'annual-salt-advection-specification.json';spec=json.loads(spec_path.read_text())
directory=root/'annual-salt-advection-gpu';directory.mkdir(exist_ok=False);started=time.perf_counter()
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
 checked(spec['override']);checked(spec['salt_override']);checked(spec['salt_generator']);checked(spec['advection_preflight'])
 r['increment_override']=install(directory)
 r['salinity_override']=install_salt(directory)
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
 @jax.jit
 def ice(carry):
  vs=carry.variables;month=(vs.time%(360*86400))/(30*86400);index=jnp.floor(month).astype('int32');fraction=month-index
  monthly=lambda name:(1-fraction)*getattr(vs,name)[...,index]+fraction*getattr(vs,name)[...,(index+1)%12]
  heat=(monthly('qnet')+monthly('qnec')*(monthly('sst_clim')-vs.temp[...,-1,vs.tau]))*vs.maskT[...,-1]
  return (vs.temp[...,-1,vs.tau]*vs.maskT[...,-1]<-1.8)&(heat<0)
 def values(amplitude,label):
  r['stage']=label;r['ordinary_calls']+=1;assert r['ordinary_calls']<=5
  carry,parameters=provider.controls(jnp.asarray([0.,0.,amplitude]),0,0);observed=[];masks=[];ices=[]
  for index in range(360):
   masks.append(np.packbits(np.asarray(carry.variables.Nsqr[...,carry.variables.tau]<0).reshape(-1)));ices.append(np.packbits(np.asarray(ice(carry)).reshape(-1)))
   carry,_=ocean.prepared.step(carry,parameters=parameters);ocean.prepared.check_status(carry)
   r['new_forward_steps']+=1;assert r['new_forward_steps']<=2160
   if index+1 in (120,240,360):observed.append(np.asarray(provider.observe(carry)));save()
  result=np.stack(observed);assert np.isfinite(result).all()
  r['evaluations'].append(dict(label=label,amplitude=amplitude,arrays=arrays(label,values=result,packed_convection_masks=np.stack(masks),packed_ice_masks=np.stack(ices),maskW=np.asarray(ocean.initial.variables.maskW)),values=result.tolist()));save();return result
 baseline=values(0.,'increment-baseline')
 check('candidate and original baseline observations',np.allclose(baseline,old_values,rtol=1e-10,atol=1e-9),float(np.max(abs(baseline-old_values))))
 r['stage']='candidate-wind-tangent';save()
 tangent_values,tangent=provider.jvp(jnp.zeros(3),jnp.asarray([0.,0.,1.]));tangent_values,tangent=np.asarray(tangent_values),np.asarray(tangent)
 r['new_tangent_steps']=360;r['new_forward_steps']+=360
 check('candidate tangent primal replay',np.allclose(tangent_values,baseline,rtol=1e-10,atol=1e-9),float(np.max(abs(tangent_values-baseline))))
 check('candidate wind product and original product',np.allclose(tangent,old_columns[2],rtol=1e-5,atol=1e-9),float(np.max(abs(tangent-old_columns[2]))))
 r['linearization']=arrays('increment-linearization',values=baseline,tangent=tangent,old_values=old_values,old_tangent=old_columns[2],cholesky=chol)
 target=whiten(tangent);previous=None
 for epsilon in spec['FD_scales']:
  plus=values(epsilon,f'increment-plus-{epsilon}');minus=values(-epsilon,f'increment-minus-{epsilon}')
  central=whiten((plus-minus)/(2*epsilon));errors=np.linalg.norm((central-target).reshape(12,15),axis=1);norms=np.linalg.norm(target.reshape(12,15),axis=1);passed=errors<=1e-8+2e-3*norms
  remainder=float(max(np.linalg.norm(whiten(plus-baseline)-epsilon*target),np.linalg.norm(whiten(minus-baseline)+epsilon*target)))
  order=None if previous is None or min(remainder,previous[1])<=1e-10 else float(np.log(previous[1]/remainder)/np.log(previous[0]/epsilon))
  r['FD'].append(dict(epsilon=epsilon,group_errors=errors.tolist(),group_norms=norms.tolist(),groups_pass=passed.tolist(),remainder_norm=remainder,previous_scale_order=order));previous=(epsilon,remainder);save()
 samples=r['FD'];resolved=all(all(row['groups_pass']) for row in samples) and ((samples[-1]['previous_scale_order'] is not None and samples[-1]['previous_scale_order']>=1.7) or max(row['remainder_norm'] for row in samples)<=1e-10)
 r.update(status='measured',stage='complete',wind_original_criterion_resolved=bool(resolved),decision='Assess salinity-advection evaluation precision as a remedy for weak wind finite differences. Preserve all original and increment-only failures. Failure closes this stand-alone candidate; a pass still needs other controls, native reverse and unchanged-prior screens before adoption or inference.')
except Exception as error:r.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
 jax.effects_barrier();r['device_memory']=jax.devices('gpu')[0].memory_stats();save()
print(json.dumps(dict(status=r['status'],stage=r['stage'],seconds=r['seconds'])),flush=True)
