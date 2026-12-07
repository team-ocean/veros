"""Verify affine observation precision and archived local branch diagnostics."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
ROOT=Path(__file__).resolve().parent

def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(x):
 assert ref(x['path'])['sha256']==x['sha256'];return Path(x['path'])
p=ROOT/'annual-wind-conditioning-gpu/result.json';r=json.loads(p.read_text());assert r['status']=='measured' and r['new_forward_steps']==r['new_tangent_steps']==360;checked(r['producer']);spec=json.loads(checked(r['specification']).read_text());checked(spec['observer']);assert all(x['passed'] for x in r['checks'])
with np.load(checked(r['linearization'])) as a:values=a['values'];tangent=a['tangent'];native=a['native_values'];native_tangent=a['native_tangent'];reference=a['reference_physical'];chol=a['cholesky']
assert np.array_equal(tangent,native_tangent)
absolute=[];centered=[]
for index,boundary in enumerate(r['boundaries']):
 with np.load(checked(boundary['arrays'])) as a:
  volume=a['area_t'][2:-2,2:-2].astype(np.longdouble)[...,None]*a['dzt'].astype(np.longdouble)*a['maskT'][2:-2,2:-2];lon=(a['xt'][2:-2]+180)%360-180;lat=a['yt'][2:-2];regions=[(lon[:,None]>-80)&(lon[:,None]<20)&(lat[None,:]>15)&(lat[None,:]<65),np.broadcast_to((lat>-65)&(lat<-30),volume.shape[:2])];full=[];shift=[];group=0
  for region in regions:
   w=volume*region[...,None];den=np.maximum(np.sum(w,axis=(0,1),dtype=np.longdouble),1)
   for name,scale in [('temp',.05),('salt',.02)]:
    field=a[name][2:-2,2:-2].astype(np.longdouble);full.extend((np.sum(field*w,axis=(0,1),dtype=np.longdouble)/den/np.longdouble(scale)).tolist());shift.extend((np.sum((field-reference[index,group].astype(np.longdouble))*w,axis=(0,1),dtype=np.longdouble)/den/np.longdouble(scale)).tolist());group+=1
  absolute.append(np.asarray(full,dtype=np.longdouble));centered.append(np.asarray(shift,dtype=np.longdouble))
absolute=np.stack(absolute);centered=np.stack(centered)
def whiten(error):return solve_triangular(chol,np.asarray(error,dtype=float).reshape(-1),lower=True)
old_error=np.linalg.norm(whiten(native[:,:60].astype(np.longdouble)-absolute).reshape(12,15),axis=1);new_error=np.linalg.norm(whiten(values[:,:60].astype(np.longdouble)-centered).reshape(12,15),axis=1);gain=old_error/np.maximum(new_error,1e-300);assert (gain[:2]>=5).all()
# Keep extended references through subtraction. The producer's display arrays
# were rounded to binary64 first; this independent precision decision is not.
reference_path=ROOT/'annual-wind-conditioning-extended-reference.npz';assert not reference_path.exists();np.savez_compressed(reference_path,absolute=absolute,centered=centered)
candidate=json.loads(checked(spec['candidate_parent']).read_text());baseline=next(x for x in candidate['evaluations'] if x['label']=='increment-baseline')
with np.load(checked(baseline['arrays'])) as a:bits=a['packed_convection_masks']
path=checked(r['conditioning_arrays']);assert path.stat().st_size<512*2**20;minimum_positive=[];minimum_negative=[];zero=0
with np.load(path) as a:
 wet=a['wet']
 for step,saved in enumerate(r['threshold_samples']):
  n=a[f'Nsqr-{step:03}'];dn=a[f'dNsqr-{step:03}'];assert np.array_equal(np.packbits((n<0).ravel()),bits[step]);assert np.isfinite(n).all() and np.isfinite(dn).all();live=wet&(dn!=0);threshold=np.zeros_like(n);np.divide(-n,dn,out=threshold,where=live);pos=live&(threshold>0);neg=live&(threshold<0);z=int(np.sum(live&(n==0)));zero+=z
  pp=None if not pos.any() else float(np.min(threshold[pos]));nn=None if not neg.any() else float(np.min(-threshold[neg]));assert pp==saved['estimated_positive_switch'] and nn==saved['estimated_negative_switch_magnitude'] and z==saved['exact_zero_Nsqr_with_nonzero_product']
  if pp is not None:minimum_positive.append((pp,step+1))
  if nn is not None:minimum_negative.append((nn,step+1))
result=dict(status='passed',producer=ref(__file__),parent=ref(p),guard=ref(ROOT/'annual-wind-conditioning-gpu-guard.json'),observer=spec['observer'],extended_reference=ref(reference_path),reference_precision_note='Independent longdouble references remain extended until subtraction. Producer display reference arrays were first rounded to float64; its display error norms remain preserved.',original_observation_group_errors=old_error.tolist(),centered_observation_group_errors=new_error.tolist(),precision_improvement=gain.tolist(),first_two_groups_improve_at_least5=True,affine_derivative_bitwise_unchanged=True,all360_native_baseline_sign_masks_bitwise=True,local_Nsqr_diagnostics=dict(minimum_positive_estimated_switch=min(minimum_positive) if minimum_positive else None,minimum_negative_estimated_switch_magnitude=min(minimum_negative) if minimum_negative else None,exact_zero_Nsqr_nonzero_product_cell_steps=zero,scope='First-order branch diagnostics only, not certified feasible control radii or a whole-response differentiability proof.'),new_ocean_steps=0,decision='Admit one separately budgeted centered evaluation at the already tested3e-6/1e-6 wind pair. The same physical profiles, derivative, covariance, noise and priors are retained; the numerical evaluation subtracts a fixed physical reference before reduction. No physics freeze, source adoption, fit or case promotion follows yet.')
(ROOT/'annual-wind-conditioning-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('original_observation_group_errors','centered_observation_group_errors','precision_improvement')},indent=2))
