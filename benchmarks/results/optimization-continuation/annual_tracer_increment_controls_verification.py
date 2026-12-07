"""Reconstruct remaining-control results, retaining the weak-group wind failure."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
ROOT=Path(__file__).resolve().parent

def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(x):
 assert ref(x['path'])['sha256']==x['sha256'];return Path(x['path'])
p=ROOT/'annual-tracer-increment-controls-gpu/result.json';r=json.loads(p.read_text());assert r['status']=='failed' and 'control2' in r['error'];checked(r['producer']);spec=json.loads(checked(r['specification']).read_text());candidate=json.loads(checked(spec['candidate_parent']).read_text());assert candidate['increment_override']['helper']==r['increment_override']['helper']
with np.load(checked(candidate['linearization'])) as a:base=a['values'];vertical=a['tangent'];chol=a['cholesky']
columns={1:vertical}
for item in r['products']:
 with np.load(checked(item['arrays'])) as a:assert np.array_equal(a['values'],base);columns[item['control']]=a['tangent']
def white(x):return solve_triangular(chol,np.asarray(x)[:,:60].reshape(-1),lower=True)
lookup={x['label']:x for x in r['evaluations']};rows=[];previous={};weak=[]
for sample in r['derivative_samples']:
 c=sample['control'];epsilon=sample['epsilon'];pair=[]
 for sign in ('plus','minus'):
  item=lookup[f'control-{c}-{sign}-{epsilon}']
  with np.load(checked(item['arrays'])) as a:assert np.array_equal(a['controls'],item['controls']);pair.append(a['values'])
 plus,minus=pair;target=white(columns[c]);norms=np.linalg.norm(target.reshape(12,15),axis=1);errors=np.linalg.norm((white((plus-minus)/(2*epsilon))-target).reshape(12,15),axis=1);passes=errors<=1e-8+2e-3*norms;rp=white(plus-base)-epsilon*target;rm=white(minus-base)+epsilon*target;rem=float(max(np.linalg.norm(rp),np.linalg.norm(rm)));prev=previous.get(c);order=None if prev is None or min(rem,prev[1])<=1e-10 else float(np.log(prev[1]/rem)/np.log(prev[0]/epsilon));resolved=prev is not None and passes.all() and prev[2] and ((order is not None and order>=1.7) or max(rem,prev[1])<=1e-10);previous[c]=(epsilon,rem,passes.all())
 assert np.array_equal(passes,sample['groups_pass']);assert rem==sample['remainder_norm'] and order==sample['previous_scale_order'] and bool(resolved)==sample['two_adjacent_scales_resolved']
 rows.append(dict(control=c,epsilon=epsilon,passing_groups=int(passes.sum()),remainder_norm=rem,order=order,adjacent_pair_resolved=bool(resolved)))
 if c==2:
  weak.append(dict(epsilon=epsilon,first_two_group_derivative_norms=norms[:2].tolist(),first_two_group_errors=errors[:2].tolist(),first_two_group_error_times_epsilon=(errors[:2]*epsilon).tolist(),first_two_fixed_thresholds=(1e-8+2e-3*norms[:2]).tolist()))
assert any(x['control']==0 and x['adjacent_pair_resolved'] for x in rows);assert not any(x['control']==2 and x['adjacent_pair_resolved'] for x in rows);assert r['finite_changes']==[]
result=dict(status='passed',producer=ref(__file__),parent=ref(p),guard=ref(ROOT/'annual-tracer-increment-controls-gpu-guard.json'),candidate_parent=spec['candidate_parent'],samples=rows,weak_early_North_Atlantic_wind_groups=weak,isopycnal_gate_passed=True,tiny_wind_gate_passed=False,original_criteria_preserved=True,new_ocean_steps=0,decision='The selected isopycnal pair passes. Tiny wind differences fail fixed per-group thresholds where early North Atlantic derivative signals are weak and error-times-amplitude is approximately an evaluation floor. Test only the already original-declared0.003/0.001 wind pair in a new bounded continuation using the saved full products. No noise/prior reduction, fitting, source adoption or native reverse admission follows yet.')
(ROOT/'annual-tracer-increment-controls-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='weak_early_North_Atlantic_wind_groups'},indent=2))
