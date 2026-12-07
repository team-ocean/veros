"""Compare the complete annual response and streamed native products on CPU."""
import hashlib,json,os
from pathlib import Path
import time,traceback
os.environ.update(JAX_PLATFORMS='cpu')
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_triangular
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
root=Path(__file__).resolve().parent
spec_path=root/'annual-cpu-backend-specification.json';spec=json.loads(spec_path.read_text())
directory=root/'annual-cpu-backend-gpu';directory.mkdir(exist_ok=False);started=time.perf_counter()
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
config=dict(parent['config'],device='cpu',artifact_directory=str(directory))
r=dict(status='running',stage='setup',producer=ref(__file__),specification=ref(spec_path),parent=spec['parent'],provenance=collect(config,source_directory=directory/'sources'),checks=[],evaluations=[],FD=[],ordinary_calls=0,new_forward_steps=0,new_tangent_steps=0,physical_change_adopted=False,noisy_fit_performed=False)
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
 local=json.loads(checked(spec['localization']).read_text());frame=next(x for x in local['snapshots'] if x['input_step']==1);initial,params=provider.controls(jnp.zeros(3),0,0);matches=[]
 with np.load(checked(frame['arrays'])) as a:
  for name,value in initial.variables.items():matches.append(np.array_equal(np.asarray(value),a['baseline_'+name]))
  for diagnostic,variables in initial.diagnostics.items():
   for name,value in variables.items():matches.append(np.array_equal(np.asarray(value),a['baseline_diagnostic_'+diagnostic+'_'+name]))
  for name,value in params.items():matches.append(np.array_equal(np.asarray(value),a['baseline_parameter_'+name]))
  assert int(initial.failure_code)==int(a['baseline_carry_failure_code']) and int(initial.failed_iteration)==int(a['baseline_carry_failed_iteration'])
 check('all original172 inputs including diagnostics and parameters bitwise',all(matches),dict(compared_fields=len(matches),model_fields=len(initial.variables.fields())))
 check('original runtime versions',all(r['provenance']['versions'][name]==parent['provenance']['versions'][name] for name in ('jax','jaxlib','numpy','scipy')),r['provenance']['versions'])
 assert provider.specifications()==[(0,0,(120,240,360))]
 with np.load(checked(parent['linearization'])) as a:old_values,old_columns,chol=a['values'],a['columns'],a['cholesky']
 def whiten(values):return solve_triangular(chol,np.asarray(values)[:,:60].reshape(-1),lower=True)
 def values(amplitude,label):
  r['stage']=label;r['ordinary_calls']+=1;assert r['ordinary_calls']<=5
  carry,parameters=provider.controls(jnp.asarray([0.,amplitude,0.]),0,0);observed=[];masks=[]
  for index in range(360):
   masks.append(np.packbits(np.asarray(carry.variables.Nsqr[...,carry.variables.tau]<0).reshape(-1)))
   carry,_=ocean.prepared.step(carry,parameters=parameters);ocean.prepared.check_status(carry)
   r['new_forward_steps']+=1;assert r['new_forward_steps']<=2160
   if index+1 in (120,240,360):
    observed.append(np.asarray(provider.observe(carry)))
    if amplitude==0:
     r.setdefault('baseline_boundaries',[]).append(dict(step=index+1,arrays=arrays('baseline-state-'+str(index+1),**{name:np.asarray(value) for name,value in carry.variables.items()})))
    save()
  result=np.stack(observed);assert np.isfinite(result).all()
  r['evaluations'].append(dict(label=label,amplitude=amplitude,arrays=arrays(label,values=result,packed_convection_masks=np.stack(masks)),values=result.tolist()));save();return result
 baseline=values(0.,'CPU-baseline')
 check('CPU and original baseline observations',np.allclose(baseline,old_values,rtol=1e-10,atol=1e-9),float(np.max(abs(baseline-old_values))))
 r['stage']='CPU-vertical-tangent';save()
 (carry,parameters),(dc,dp)=jax.jvp(lambda z:provider.controls(z,0,0),(jnp.zeros(3),),(jnp.asarray([0.,1.,0.]),))
 product=jax.jit(lambda c,p,d,q:jax.jvp(lambda state,params:ocean.prepared.step(state,parameters=params)[0],(c,p),(d,q)))
 tangent_values=[];tangent=[];r['boundary_primals']=[]
 for index in range(360):
  carry,dc=product(carry,parameters,dc,dp);ocean.prepared.check_status(carry);r['new_tangent_steps']+=1;r['new_forward_steps']+=1
  if index+1 in (120,240,360):
   value,derivative=jax.jvp(provider.observe,(carry,),(dc,));tangent_values.append(np.asarray(value));tangent.append(np.asarray(derivative))
   row=next(x for x in r['baseline_boundaries'] if x['step']==index+1)
   with np.load(checked(row['arrays'])) as a:parity=[dict(field=name,bitwise=bool(np.array_equal(np.asarray(value),a[name])),maximum_difference=float(np.max(abs(np.asarray(value).astype(float)-a[name].astype(float))))) for name,value in carry.variables.items()]
   r['boundary_primals'].append(dict(step=index+1,fields=parity));check('all125 CPU tangent primal fields bitwise at'+str(index+1),len(parity)==125 and all(x['bitwise'] for x in parity),dict(fields=len(parity)))
 tangent_values,tangent=np.stack(tangent_values),np.stack(tangent)
 check('CPU tangent primal replay',np.allclose(tangent_values,baseline,rtol=1e-10,atol=1e-9),float(np.max(abs(tangent_values-baseline))))
 check('CPU vertical product and original product',np.allclose(tangent,old_columns[1],rtol=1e-5,atol=1e-9),float(np.max(abs(tangent-old_columns[1]))))
 r['linearization']=arrays('CPU-linearization',values=baseline,tangent=tangent,old_values=old_values,old_tangent=old_columns[1],cholesky=chol)
 target=whiten(tangent);previous=None
 for epsilon in spec['FD_scales']:
  plus=values(epsilon,f'CPU-plus-{epsilon}');minus=values(-epsilon,f'CPU-minus-{epsilon}')
  central=whiten((plus-minus)/(2*epsilon));errors=np.linalg.norm((central-target).reshape(12,15),axis=1);norms=np.linalg.norm(target.reshape(12,15),axis=1);passed=errors<=1e-8+2e-3*norms
  remainder=float(max(np.linalg.norm(whiten(plus-baseline)-epsilon*target),np.linalg.norm(whiten(minus-baseline)+epsilon*target)))
  order=None if previous is None or min(remainder,previous[1])<=1e-10 else float(np.log(previous[1]/remainder)/np.log(previous[0]/epsilon))
  r['FD'].append(dict(epsilon=epsilon,group_errors=errors.tolist(),group_norms=norms.tolist(),groups_pass=passed.tolist(),remainder_norm=remainder,previous_scale_order=order));previous=(epsilon,remainder);save()
 samples=r['FD'];resolved=all(all(row['groups_pass']) for row in samples) and ((samples[-1]['previous_scale_order'] is not None and samples[-1]['previous_scale_order']>=1.7) or max(row['remainder_norm'] for row in samples)<=1e-10)
 r.update(status='measured',stage='complete',vertical_original_criterion_resolved=bool(resolved),decision='Assess whether the full-response Taylor floor persists on CPU with identical sources, exact input and fresh native products. Retain original GPU failures. A CPU pass needs native reverse and other controls/useful updates before inference; a failure rejects accelerator arithmetic as the sole sufficient explanation without identifying a unique mechanism.')
except Exception as error:r.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
 jax.effects_barrier();r['device_memory']=jax.devices('cpu')[0].memory_stats();save()
print(json.dumps(dict(status=r['status'],stage=r['stage'],seconds=r['seconds'])),flush=True)
