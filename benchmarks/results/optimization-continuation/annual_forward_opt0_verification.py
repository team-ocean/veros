"""Verify unchanged ordinary annual responses under backend opt0."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
root=Path(__file__).resolve().parent

def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
path=root/'annual-forward-opt0-gpu/result.json';r=json.loads(path.read_text());assert r['status']=='measured' and r['stage']=='complete';checked(r['specification']);checked(r['producer']);parent=json.loads(checked(r['parent']).read_text());scales=json.loads((root/'noisy-annual-fixed-scale-probe-gpu/result.json').read_text())
with np.load(checked(r['default_endpoint'])) as a,np.load(checked(r['opt0_endpoint'])) as b:
 assert a.files==b.files and len(a.files)==125
 assert all(np.array_equal(a[name],b[name]) for name in a.files)
with np.load(checked(r['linearization'])) as a:
 baseline,tangent,old,chol=a['values'],a['tangent'],a['old_values'],a['cholesky'];assert np.array_equal(baseline,old)
 def whiten(v):return solve_triangular(chol,np.asarray(v)[:,:60].reshape(-1),lower=True)
 target=whiten(tangent);results=[];previous=None
 for row in r['FD']:
  epsilon=row['epsilon'];old_sample=next(x for x in scales['derivative_samples'] if x['control']==1 and x['epsilon']==epsilon)
  with np.load(checked(old_sample['arrays'])) as old_pair:
   values={}
   for sign in ('plus','minus'):
    current=next(x for x in r['evaluations'] if x['label']==f'opt0-{sign}-{epsilon}')
    with np.load(checked(current['arrays'])) as p:values[sign]=p['values'];assert np.array_equal(values[sign],old_pair[sign])
   central=whiten((values['plus']-values['minus'])/(2*epsilon));errors=np.linalg.norm((central-target).reshape(12,15),axis=1);norms=np.linalg.norm(target.reshape(12,15),axis=1)
   assert np.array_equal(errors<=1e-8+2e-3*norms,row['groups_pass'])
   remainder=float(max(np.linalg.norm(whiten(values['plus']-baseline)-epsilon*target),np.linalg.norm(whiten(values['minus']-baseline)+epsilon*target)));assert remainder==row['remainder_norm'];order=None if previous is None else float(np.log(previous[1]/remainder)/np.log(previous[0]/epsilon));previous=(epsilon,remainder)
   results.append(dict(epsilon=epsilon,original_pair_bitwise=True,remainder_norm=remainder,previous_scale_order=order))
assert not r['comparison_with_original_product_passes']
result=dict(status='passed',producer=ref(__file__),parent=ref(path),guard=ref(root/'annual-forward-opt0-gpu-guard.json'),baseline_native_fields_bitwise=125,all_original_observation_pairs_bitwise=True,FD=results,decision='Ordinary backend optimization level zero leaves the measured annual baseline and both original perturbation pairs bitwise unchanged, including the failed Taylor floor. This execution distinction cannot explain the floor. No new AD composition, scientific admission, compiler mechanism or physical adoption is established.',annual_admission_promoted=False,new_ocean_steps=0)
(root/'annual-forward-opt0-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
