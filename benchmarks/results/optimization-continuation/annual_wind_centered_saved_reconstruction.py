"""Recover fixed-reference projections from preserved native boundary fields."""
import hashlib,json,os,types,time
from pathlib import Path
os.environ.update(JAX_PLATFORMS='cuda,cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false')
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_triangular
from centered_profile_observation import observe
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'annual-wind-centered-saved-reconstruction';OUT.mkdir(exist_ok=False);START=time.perf_counter()
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(x):
 assert ref(x['path'])['sha256']==x['sha256'];return Path(x['path'])
p=ROOT/'annual-wind-centered-gpu/result.json';r=json.loads(p.read_text());assert r['status']=='failed';spec=json.loads(checked(r['specification']).read_text());checked(spec['observer']);conditioning=json.loads(checked(r['conditioning_parent']).read_text())
with np.load(checked(conditioning['linearization'])) as a:fixed_profile_reference=a['reference_physical'];baseline=a['values'];tangent=a['tangent'];chol=a['cholesky']
scales=np.tile(np.repeat([.05,.02],15),2)
@jax.jit
def project(temperature,salinity,area,dzt,mask,north,south,reference_physical,scalars):
 vs=types.SimpleNamespace(temp=temperature[...,None],salt=salinity[...,None],tau=0);carry=types.SimpleNamespace(variables=vs)
 ocean=types.SimpleNamespace(north=north,south=south,volume=lambda carry:area[2:-2,2:-2,None]*dzt*mask[2:-2,2:-2],observation_scales=jnp.concatenate((jnp.asarray(scales),jnp.ones(4))),observe=lambda carry:jnp.concatenate((jnp.zeros(60),scalars)))
 return observe(ocean,carry,reference_physical)
rows=[];maximum_affine_error=0.;maximum_extended_error=0.
for row in r['evaluations']:
 with np.load(checked(row['arrays'])) as a:native=a['native_values'];point=a['controls']
 corrected=[];extended=[]
 for boundary in [x for x in r['profile_boundaries'] if x['label']==row['label']]:
  index=boundary['index']
  with np.load(checked(boundary['arrays'])) as a:
   lon=(a['xt'][2:-2]+180)%360-180;lat=a['yt'][2:-2];north=(lon[:,None]>-80)&(lon[:,None]<20)&(lat[None,:]>15)&(lat[None,:]<65);south=np.broadcast_to((lat>-65)&(lat<-30),north.shape);volume=a['area_t'][2:-2,2:-2].astype(np.longdouble)[...,None]*a['dzt'].astype(np.longdouble)*a['maskT'][2:-2,2:-2]
   corrected.append(np.asarray(project(*[jnp.asarray(a[name]) for name in ('temp','salt','area_t','dzt','maskT')],jnp.asarray(north),jnp.asarray(south),jnp.asarray(fixed_profile_reference[index]),jnp.asarray(native[index,60:]))))
   values=[];group=0
   for region in (north,south):
    weight=volume*region[...,None];den=np.maximum(np.sum(weight,axis=(0,1),dtype=np.longdouble),1)
    for name,scale in [('temp',.05),('salt',.02)]:values.extend((np.sum((a[name][2:-2,2:-2].astype(np.longdouble)-fixed_profile_reference[index,group].astype(np.longdouble))*weight,axis=(0,1),dtype=np.longdouble)/den/np.longdouble(scale)).tolist());group+=1
   extended.append(np.asarray(values,dtype=np.longdouble))
 corrected=np.stack(corrected);extended=np.stack(extended);affine=float(np.max(abs(corrected[:,:60]+fixed_profile_reference.reshape(3,60)/scales-native[:,:60])));precision=float(np.max(abs(corrected[:,:60].astype(np.longdouble)-extended)));maximum_affine_error=max(maximum_affine_error,affine);maximum_extended_error=max(maximum_extended_error,precision);assert affine<1e-9 and precision<1e-11
 path=OUT/(row['label']+'.npz');np.savez_compressed(path,values=corrected,native_values=native,extended_profiles=extended,controls=point);rows.append(dict(label=row['label'],controls=point.tolist(),arrays=ref(path)))
def white(x):return solve_triangular(chol,np.asarray(x)[:,:60].reshape(-1),lower=True)
metrics=[];previous=None;target=white(tangent)
for epsilon in (1e-5,3e-6):
 pair=[]
 for sign in (1,-1):
  row=next(x for x in rows if x['controls'][2]==sign*epsilon)
  with np.load(checked(row['arrays'])) as a:pair.append(a['values'])
 plus,minus=pair;errors=np.linalg.norm((white((plus-minus)/(2*epsilon))-target).reshape(12,15),axis=1);norms=np.linalg.norm(target.reshape(12,15),axis=1);rp=white(plus-baseline)-epsilon*target;rm=white(minus-baseline)+epsilon*target;remainder=float(max(np.linalg.norm(rp),np.linalg.norm(rm)));order=None if previous is None or min(remainder,previous[1])<=1e-10 else float(np.log(previous[1]/remainder)/np.log(previous[0]/epsilon));previous=(epsilon,remainder);metrics.append(dict(epsilon=epsilon,groups_pass=(errors<=1e-8+2e-3*norms).tolist(),group_errors=errors.tolist(),group_norms=norms.tolist(),remainder_norm=remainder,order=order))
result=dict(status='reconstructed',producer=ref(__file__),failed_driver=ref(p),observer=spec['observer'],conditioning_parent=r['conditioning_parent'],corrected_evaluations=rows,maximum_affine_identity_error=maximum_affine_error,maximum_centered_error_against_extended=maximum_extended_error,samples=metrics,new_ocean_steps=0,new_AD_calls=0,seconds=time.perf_counter()-START,driver_error='Inside values(), the name reference was reassigned to the convection baseline mask. The saved native trajectories/absolute observations and boundary projection inputs are valid. Correct fixed physical reference projections are reconstructed here without repeating dynamics.',decision='Preserve the failed driver and all physical responses. Use these corrected projections and activity masks to distinguish numerical projection error from actual finite active-set effects. No original criterion or physical model changes.')
(OUT/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('status','maximum_affine_identity_error','maximum_centered_error_against_extended','samples')},indent=2))
