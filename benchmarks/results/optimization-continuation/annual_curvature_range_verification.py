"""Reconstruct the new annual range test from immutable saved observations."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
root=Path(__file__).resolve().parent

def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
path=root/'annual-curvature-range-gpu/result.json';r=json.loads(path.read_text());assert r['status']=='measured' and r['stage']=='complete';checked(r['producer']);spec=json.loads(checked(r['specification']).read_text());parent=json.loads(checked(r['parent']).read_text());assert all(x['passed'] for x in r['checks']) and r['checks'][0]['detail']['compared_fields']==172
with np.load(checked(parent['linearization'])) as a:base=a['values'];jac=a['columns'][1];chol=a['cholesky']
def white(value):return solve_triangular(chol,np.asarray(value)[:,:60].reshape(-1),lower=True)
target=white(jac);norm=np.linalg.norm(target.reshape(12,15),axis=1);rows=[];previous=None
for epsilon,saved in zip(spec['scales'],r['samples']):
 pair=[]
 for sign in (1,-1):
  row=next(x for x in r['evaluations'] if x['controls']==[0.,sign*epsilon,0.])
  with np.load(checked(row['arrays'])) as a:
   assert np.array_equal(a['controls'],row['controls']);pair.append(a['values'])
 plus,minus=pair;error=np.linalg.norm((white((plus-minus)/(2*epsilon))-target).reshape(12,15),axis=1);passed=error<=1e-8+2e-3*norm
 rp=white(plus-base)-epsilon*target;rm=white(minus-base)+epsilon*target;remainder=float(max(np.linalg.norm(rp),np.linalg.norm(rm)));order=None if previous is None else float(np.log(previous[1]/remainder)/np.log(previous[0]/epsilon));previous=(epsilon,remainder)
 assert np.array_equal(passed,saved['groups_pass']);np.testing.assert_allclose(error,saved['group_errors'],rtol=1e-14,atol=1e-17);assert remainder==saved['remainder_norm'];assert order==saved['previous_scale_order']
 rows.append(dict(epsilon=epsilon,all12_groups_pass=bool(passed.all()),remainder_norm=remainder,order=order,even_norm=float(np.linalg.norm((rp+rm)/2)),odd_norm=float(np.linalg.norm((rp-rm)/2))))
gate=all(x['all12_groups_pass'] for x in rows) and (rows[-1]['order']>=1.7 or max(x['remainder_norm'] for x in rows)<=1e-10);assert not gate and gate==r['vertical_gate_at_new_scales'];assert r['new_forward_steps']==1440 and r['new_AD_calls']==0
result=dict(status='passed',producer=ref(__file__),parent=ref(path),guard=ref(root/'annual-curvature-range-gpu-guard.json'),checks=r['checks'],samples=rows,annual_Taylor_gate_passed=gate,smaller_amplitude_hypothesis='rejected as sufficient at both independently selected scales',original_failures_preserved=True,new_ocean_steps=0,decision='Stop smaller-amplitude trials under this hypothesis. All finite-difference groups pass but the full annual Taylor floor remains unresolved. A conditioning/error-attribution investigation needs its own admission; no noisy inference or matrix promotion follows.')
(root/'annual-curvature-range-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
