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
spec_path=root/'annual-wind-conditioning-specification.json';spec=json.loads(spec_path.read_text())
directory=root/'annual-wind-conditioning-gpu';directory.mkdir(exist_ok=False);started=time.perf_counter()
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
 candidate=json.loads(checked(spec['candidate_parent']).read_text());assert candidate['increment_override']['helper']==r['increment_override']['helper'];controls=json.loads(checked(spec['products_parent']).read_text());wind=next(x for x in controls['products'] if x['control']==2)
 with np.load(checked(candidate['linearization'])) as a:expected_baseline=a['values'];chol=a['cholesky']
 with np.load(checked(wind['arrays'])) as a:expected_wind=a['tangent']
 original_scale=np.asarray(ocean.observation_scales)[:60].reshape(4,15);reference=(expected_baseline[:,:60].reshape(3,4,15)*original_scale[None]).astype(float);r['reference']=arrays('fixed-profile-reference',reference_physical=reference,cholesky=chol)
 from centered_profile_observation import observe as centered_profiles
 centered=jax.jit(lambda carry,reference:centered_profiles(ocean,carry,reference));point=jnp.zeros(3);direction=jnp.asarray([0.,0.,1.]);(carry,parameters),(dc,dp)=jax.jvp(lambda z:provider.controls(z,0,0),(point,),(direction,));carry,parameters=provider.controls(point,0,0)
 baseline_bits=next(x for x in candidate['evaluations'] if x['label']=='increment-baseline')
 with np.load(checked(baseline_bits['arrays'])) as a:expected_masks=a['packed_convection_masks']
 wet=np.asarray(carry.variables.maskW).copy();wet[:2]=wet[-2:]=False;wet[:,:2]=wet[:,-2:]=False;wet[...,-1]=False
 native_values=[];native_tangents=[];centered_values=[];centered_tangents=[];reference_absolute=[];reference_centered=[];r['threshold_samples']=[];r['boundaries']=[]
 path=directory/'baseline-Nsqr-and-wind-products.npz';archive=zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1)
 def stream(name,value):
  with archive.open(name+'.npy','w',force_zip64=True) as out:np.lib.format.write_array(out,np.asarray(value),allow_pickle=False)
 stream('wet',wet)
 try:
  r['stage']='coupled-native-wind-conditioning';save()
  for step in range(360):
   vs=carry.variables;n=np.asarray(vs.Nsqr[...,vs.tau]);dn=np.asarray(dc.variables.Nsqr[...,vs.tau]);assert np.isfinite(n).all() and np.isfinite(dn).all();assert np.array_equal(np.packbits((n<0).ravel()),expected_masks[step]);stream(f'Nsqr-{step:03}',n);stream(f'dNsqr-{step:03}',dn)
   live=wet&(dn!=0);threshold=np.zeros_like(n);np.divide(-n,dn,out=threshold,where=live);positive=live&(threshold>0);negative=live&(threshold<0);zero=live&(n==0)
   item=dict(input_step=step+1,exact_zero_Nsqr_with_nonzero_product=int(zero.sum()),estimated_positive_switch=None if not positive.any() else float(np.min(threshold[positive])),estimated_negative_switch_magnitude=None if not negative.any() else float(np.min(-threshold[negative])))
   r['threshold_samples'].append(item)
   _,dc=provider.tangent_step(carry,parameters,dc,dp);carry,_=ocean.prepared.step(carry,parameters=parameters);ocean.prepared.check_status(carry);r['new_forward_steps']+=1;r['new_tangent_steps']+=1
   if step+1 in (120,240,360):
    index=(step+1)//120-1;value,derivative=jax.jvp(provider.observe,(carry,),(dc,));cv,cd=jax.jvp(lambda c:centered(c,jnp.asarray(reference[index])),(carry,),(dc,));native_values.append(np.asarray(value));native_tangents.append(np.asarray(derivative));centered_values.append(np.asarray(cv));centered_tangents.append(np.asarray(cd))
    v=carry.variables;p=directory/f'boundary-{step+1}.npz';np.savez_compressed(p,temp=np.asarray(v.temp[...,v.tau]),salt=np.asarray(v.salt[...,v.tau]),area_t=np.asarray(v.area_t),dzt=np.asarray(v.dzt),maskT=np.asarray(v.maskT),xt=np.asarray(v.xt),yt=np.asarray(v.yt),reference_physical=reference[index]);r['boundaries'].append(dict(relative_day=step+1,arrays=ref(p)))
    volume=np.asarray(v.area_t[2:-2,2:-2],dtype=np.longdouble)[...,None]*np.asarray(v.dzt,dtype=np.longdouble)*np.asarray(v.maskT[2:-2,2:-2]);absolute=[];shifted=[];group=0
    for region in (np.asarray(ocean.north),np.asarray(ocean.south)):
     weights=volume*region[...,None];den=np.maximum(np.sum(weights,axis=(0,1),dtype=np.longdouble),1)
     for name in ('temp','salt'):
      field=np.asarray(getattr(v,name)[2:-2,2:-2,:,v.tau],dtype=np.longdouble);absolute.extend((np.sum(field*weights,axis=(0,1),dtype=np.longdouble)/den/original_scale[group]).tolist());shifted.extend((np.sum((field-reference[index,group].astype(np.longdouble))*weights,axis=(0,1),dtype=np.longdouble)/den/original_scale[group]).tolist());group+=1
    reference_absolute.append(np.asarray(absolute,dtype=float));reference_centered.append(np.asarray(shifted,dtype=float));save()
 finally:archive.close()
 native_values=np.stack(native_values);native_tangents=np.stack(native_tangents);centered_values=np.stack(centered_values);centered_tangents=np.stack(centered_tangents);reference_absolute=np.stack(reference_absolute);reference_centered=np.stack(reference_centered)
 check('all original candidate baseline observations bitwise',np.array_equal(native_values,expected_baseline),float(np.max(abs(native_values-expected_baseline))))
 check('ordinary canonical wind product unchanged',np.allclose(native_tangents,expected_wind,rtol=1e-10,atol=1e-12),float(np.max(abs(native_tangents-expected_wind))))
 check('affine-coordinate derivative unchanged',np.allclose(centered_tangents,native_tangents,rtol=1e-10,atol=1e-12),float(np.max(abs(centered_tangents-native_tangents))))
 offset=reference.reshape(3,60)/original_scale.reshape(1,60);check('affine-coordinate value identity at original primal criterion',np.allclose(centered_values[:,:60]+offset,native_values[:,:60],rtol=1e-10,atol=1e-9),float(np.max(abs(centered_values[:,:60]+offset-native_values[:,:60]))))
 old_error=solve_triangular(chol,(native_values[:,:60]-reference_absolute).reshape(-1),lower=True);new_error=solve_triangular(chol,(centered_values[:,:60]-reference_centered).reshape(-1),lower=True);old_groups=np.linalg.norm(old_error.reshape(12,15),axis=1);new_groups=np.linalg.norm(new_error.reshape(12,15),axis=1);gain=old_groups/np.maximum(new_groups,1e-300);admit=bool(np.all(gain[:2]>=5))
 r['observer_precision']=dict(original_group_errors=old_groups.tolist(),centered_group_errors=new_groups.tolist(),improvement=gain.tolist(),weak_first_two_groups_improve_at_least5=admit)
 r['linearization']=arrays('wind-centered-linearization',values=centered_values,tangent=centered_tangents,native_values=native_values,native_tangent=native_tangents,reference_absolute=reference_absolute,reference_centered=reference_centered,reference_physical=reference,cholesky=chol)
 r['conditioning_arrays']=ref(path);r.update(status='measured',stage='conditioning_complete',centered_FD_preflight_admitted=admit,physical_observation_changed=False,noisy_fit_performed=False,decision='The affine centering keeps the same physical profiles, covariance, likelihood and exact derivative. Only if independent extended-arithmetic weak-group precision improves>=5x is a separately admitted centered evaluation at the already tested tiny wind pair justified. Estimated Nsqr thresholds are local linear diagnostics, not certified branch radii or a physical-policy adoption. Every old failure remains.')

except Exception as error:r.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
 jax.effects_barrier();r['device_memory']=jax.devices('gpu')[0].memory_stats();save()
print(json.dumps(dict(status=r['status'],stage=r['stage'],seconds=r['seconds'])),flush=True)
