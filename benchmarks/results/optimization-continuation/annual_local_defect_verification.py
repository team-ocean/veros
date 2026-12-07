"""Reconstruct profile defects and audit complete saved continuation inputs."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
root=Path(__file__).resolve().parent

def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
path=root/'annual-local-defect-v2-gpu/result.json';r=json.loads(path.read_text());assert r['status']=='measured' and r['stage']=='complete'
spec=json.loads(checked(r['specification']).read_text());checked(r['producer']);parent=json.loads(checked(r['parent']).read_text());scales=json.loads(checked(spec['scales']).read_text());old_sample=next(x for x in scales['derivative_samples'] if x['control']==1 and x['epsilon']==1e-6)
with np.load(checked(parent['prepared_state'])) as a:schema={name:(a[name].shape,a[name].dtype) for name in a.files};initial_tau=int(a['tau'])
with np.load(checked(parent['linearization'])) as a:old_values,old_tangent,chol=a['values'],a['columns'][1],a['cholesky']
with np.load(checked(old_sample['arrays'])) as a:old_plus,old_minus=a['plus'],a['minus']
with np.load(checked(r['series'])) as a:
 baseline,plus,minus,tangent=(a[name] for name in ('baseline','plus','minus','tangent'));assert baseline.shape==plus.shape==minus.shape==tangent.shape==(360,64)
 boundaries=np.array([119,239,359]);assert np.array_equal(baseline[boundaries],old_values);assert np.array_equal(plus[boundaries],old_plus) and np.array_equal(minus[boundaries],old_minus)
 np.testing.assert_allclose(tangent[boundaries],old_tangent,rtol=1e-5,atol=1e-9)
 positive=solve_triangular(chol[:60,:60],(plus-baseline-1e-6*tangent)[:,:60].T,lower=True).T;negative=solve_triangular(chol[:60,:60],(minus-baseline+1e-6*tangent)[:,:60].T,lower=True).T
 remainder=np.maximum(np.linalg.norm(positive,axis=1),np.linalg.norm(negative,axis=1));even=np.linalg.norm((positive+negative)/2,axis=1);odd=np.linalg.norm((positive-negative)/2,axis=1)
 for name,values in [('marginal_remainder',remainder),('marginal_even',even),('marginal_odd',odd)]:np.testing.assert_allclose(values,a[name],rtol=1e-12,atol=1e-18)
 assert np.array_equal(a['fields'],spec['fields']);assert a['field_metrics'].shape==(360,len(spec['fields']),6);assert np.isfinite(a['field_metrics']).all() and np.min(a['field_metrics'])>=0
 thresholds=[]
 for threshold in spec['snapshot_thresholds']:
  hit=np.flatnonzero(remainder>=threshold)
  if hit.size:thresholds.append(dict(threshold=threshold,first_relative_step=int(hit[0])+1,remainder=float(remainder[hit[0]])))
 for snapshot in r['snapshots']:
  expected=next(x for x in thresholds if x['threshold']==snapshot['profile_remainder_threshold']);assert expected['first_relative_step']==snapshot['input_step'];step=snapshot['input_step']
  with np.load(checked(snapshot['arrays'])) as frame:
   for label in ('baseline','plus','minus','tangent'):
    for name,(shape,dtype) in schema.items():
     key=label+'_'+name
     if label=='tangent' and not np.issubdtype(dtype,np.floating):assert key not in frame;continue
     assert frame[key].shape==shape
     if np.issubdtype(frame[key].dtype,np.floating):assert np.isfinite(frame[key]).all()
    if label!='tangent':
     assert int(frame[label+'_itt'])==360+step-1;assert float(frame[label+'_time'])==(360+step-1)*86400;assert int(frame[label+'_tau'])==(initial_tau+step-1)%3
     assert int(frame[label+'_carry_failure_code'])==0 and int(frame[label+'_carry_failed_iteration'])==-1
     for diagnostic,names in snapshot['diagnostic_fields'][label].items():
      for name in names:assert label+'_diagnostic_'+diagnostic+'_'+name in frame
 assert len(r['snapshots'])==len(thresholds)
 final_positive=solve_triangular(chol,(plus[boundaries]-baseline[boundaries]-1e-6*tangent[boundaries])[:,:60].reshape(-1),lower=True);final_negative=solve_triangular(chol,(minus[boundaries]-baseline[boundaries]+1e-6*tangent[boundaries])[:,:60].reshape(-1),lower=True)
 annual_remainder=float(max(np.linalg.norm(final_positive),np.linalg.norm(final_negative)));assert annual_remainder>1e-10
result=dict(status='passed',producer=ref(__file__),parent=ref(path),guard=ref(root/'annual-local-defect-v2-gpu-guard.json'),initial_zero_step_driver_failure=spec['initial_attempt'],baseline_and_perturbed_boundaries_bitwise=True,original_global_product_matches=True,profile_threshold_crossings=thresholds,annual_remainder_norm=annual_remainder,complete_input_snapshots=r['snapshots'],maximum_marginal_remainder=float(np.max(remainder)),maximum_marginal_remainder_relative_step=int(np.argmax(remainder))+1,scope='Independent observation/error-curve reconstruction and full native/diagnostic snapshot schema audit. Per-field local product metrics remain diagnostic measurements requiring selected one-step replay before a causal or numerical-error-bound claim.',annual_admission_promoted=False,new_ocean_steps=0)
(root/'annual-local-defect-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('status','profile_threshold_crossings','annual_remainder_norm','maximum_marginal_remainder','maximum_marginal_remainder_relative_step')},indent=2))
