"""Reconstruct ordinary CPU curvature without treating GPU AD as CPU acceptance."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
root=Path(__file__).resolve().parent

def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
p=root/'annual-cpu-curvature-cpu/result.json';r=json.loads(p.read_text());assert r['status']=='measured' and r['new_forward_steps']==1440 and r['new_AD_calls']==0;checked(r['producer']);spec=json.loads(checked(r['specification']).read_text());parent=json.loads(checked(spec['CPU_parent']).read_text());assert parent['status']=='failed' and parent['new_tangent_steps']==120 and not parent['checks'][-1]['passed'];assert all(x['passed'] for x in r['checks']);assert parent['checks'][0]['detail']['maximum_relative_coefficient_error']<1e-13
with np.load(checked(r['linearization'])) as a:base=a['values'];gpu_target=a['tangent'];chol=a['cholesky']
with np.load(checked(r['reused_CPU_baseline'])) as a:assert np.array_equal(a['values'],base)
# Independently reconstruct the reused ordinary baseline's physical profiles.
profile_error=0.
for index,boundary in enumerate(parent['baseline_boundaries']):
 with np.load(checked(boundary['arrays'])) as a:
  tau=int(a['tau']);area=a['area_t'][2:-2,2:-2].astype(np.longdouble);volume=area[...,None]*a['dzt'].astype(np.longdouble)*a['maskT'][2:-2,2:-2];lon=(a['xt'][2:-2]+180)%360-180;lat=a['yt'][2:-2]
  north=(lon[:,None]>-80)&(lon[:,None]<20)&(lat[None,:]>15)&(lat[None,:]<65);south=np.broadcast_to((lat>-65)&(lat<-30),area.shape);profiles=[]
  for region in (north,south):
   weight=volume*region[...,None];den=np.maximum(np.sum(weight,axis=(0,1),dtype=np.longdouble),1)
   for tracer,scale in (('temp',.05),('salt',.02)):profiles.extend((np.sum(a[tracer][2:-2,2:-2,:,tau].astype(np.longdouble)*weight,axis=(0,1),dtype=np.longdouble)/den/np.longdouble(scale)).tolist())
  error=float(np.max(abs(np.asarray(profiles,dtype=float)-base[index,:60])));profile_error=max(profile_error,error);assert error<1e-11
with np.load(checked(parent['pressure_operator'])) as a,np.load(checked(r['pressure_operator'])) as b:assert all(np.array_equal(a[name],b[name]) for name in a.files)
def white(value):return solve_triangular(chol,np.asarray(value)[:,:60].reshape(-1),lower=True)
lookup={x['label']:x for x in r['evaluations']};rows=[];previous=None;extended_difference=0.
for sample in r['FD']:
 epsilon=sample['epsilon'];values=[]
 for sign in ('plus','minus'):
  with np.load(checked(lookup[f'CPU-{sign}-{epsilon}']['arrays'])) as a:values.append(a['values'])
 plus,minus=values;even=float(np.linalg.norm(white((plus+minus)/2-base)));extended=(plus.astype(np.longdouble)+minus.astype(np.longdouble))/2-base.astype(np.longdouble);extended_norm=float(np.linalg.norm(white(extended.astype(float))));extended_difference=max(extended_difference,abs(even-extended_norm));assert abs(even-extended_norm)<1e-11
 order=None if previous is None or min(even,previous[1])<=1e-10 else float(np.log(previous[1]/even)/np.log(previous[0]/epsilon));previous=(epsilon,even)
 assert even==sample['symmetric_even_norm'] and order==sample['symmetric_even_order'];rows.append(dict(epsilon=epsilon,symmetric_even_norm=even,order=order,independent_extended_symmetric_norm=extended_norm,GPU_target_comparison_diagnostic_only=True))
criterion=(rows[-1]['order'] is not None and rows[-1]['order']>=1.7) or max(x['symmetric_even_norm'] for x in rows)<=1e-10;assert not criterion and criterion==r['symmetric_necessary_criterion_passed']
result=dict(status='passed',producer=ref(__file__),parent=ref(p),guard=ref(root/'annual-cpu-curvature-cpu-guard.json'),failed_CPU_derivative_admission=spec['CPU_parent'],reused_baseline_profile_extended_reconstruction_maximum_error=profile_error,exact_reused_CPU_operator=True,samples=rows,symmetric_necessary_criterion_passed=criterion,maximum_extended_metric_arithmetic_difference=extended_difference,CPU_derivative_admission_promoted=False,new_ocean_steps=0,new_AD_calls=0,decision='The ordinary CPU symmetric curvature retains a floor at unchanged scales independently of any AD target. Accelerator-only arithmetic is insufficient to explain the annual ordinary-response floor. Preserve both original GPU failures and the separately failed CPU tangent-primal replay. Neither numerical derivative admission nor inference follows.')
(root/'annual-cpu-curvature-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
