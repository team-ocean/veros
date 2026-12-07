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
p=ROOT/'annual-tracer-increment-wind-mid-gpu/result.json';r=json.loads(p.read_text());assert r['status']=='failed' and 'wind original' in r['error'];checked(r['producer']);spec=json.loads(checked(r['specification']).read_text());candidate=json.loads(checked(spec['candidate_parent']).read_text());assert candidate['increment_override']['helper']==r['increment_override']['helper']
with np.load(checked(candidate['linearization'])) as a:base=a['values'];vertical=a['tangent'];chol=a['cholesky']
columns={1:vertical}
for item in r['reused_products']:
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
 rows.append(dict(control=c,epsilon=epsilon,passing_groups=int(passes.sum()),remainder_norm=rem,order=order,adjacent_pair_resolved=bool(resolved),positive_remainder=float(np.linalg.norm(rp)),negative_remainder=float(np.linalg.norm(rm)),positive_change_norm=float(np.linalg.norm(white(plus-base))),negative_change_norm=float(np.linalg.norm(white(minus-base)))))
 if c==2:
  weak.append(dict(epsilon=epsilon,first_two_group_derivative_norms=norms[:2].tolist(),first_two_group_errors=errors[:2].tolist(),first_two_group_error_times_epsilon=(errors[:2]*epsilon).tolist(),first_two_fixed_thresholds=(1e-8+2e-3*norms[:2]).tolist()))
assert json.loads(checked(spec['failed_controls_verification']).read_text())['isopycnal_gate_passed'];assert not any(x['control']==2 and x['adjacent_pair_resolved'] for x in rows);assert r['finite_changes']==[]
baseline_row=next(x for x in candidate['evaluations'] if x['label']=='increment-baseline')
with np.load(checked(baseline_row['arrays'])) as a:baseline_masks=a['packed_convection_masks']
activities=[];ice_masks={}
for row in r['evaluations']:
 with np.load(checked(row['arrays'])) as a:
  shape=tuple(a['mask_shape']);n=int(np.prod(shape));masks=np.unpackbits(a['packed_convection_masks'],axis=1,count=n).reshape((360,)+shape).astype(bool);bm=np.unpackbits(baseline_masks,axis=1,count=n).reshape((360,)+shape).astype(bool);ice_masks[row['label']]=np.unpackbits(a['packed_ice_masks'],axis=1,count=shape[0]*shape[1]).reshape((360,shape[0],shape[1])).astype(bool)
  with np.load(checked(candidate['parent'])) if False else np.load(checked(json.loads(checked(candidate['parent']).read_text())['prepared_state'])) as geometry:wet=geometry['maskW'].copy();wet[:2]=wet[-2:]=False;wet[:,:2]=wet[:,-2:]=False;wet[...,-1]=False
  counts=np.sum((masks!=bm)&wet[None],axis=(1,2,3));assert np.array_equal(counts,a['convection_changes']);assert int(counts.sum())==row['changed_wet_internal_convection_steps'];first=None if not counts.any() else int(np.flatnonzero(counts)[0])+1;assert first==row['first_changed_step']
  if first:
   with np.load(checked(row['first_changed_input'])) as f:assert np.array_equal(f['actual_kappaH'],np.where(f['Nsqr']<0,1.,float(f['background_kappaH'])));assert np.array_equal(f['baseline_mask'],bm[first-1]);assert int(np.sum(((f['Nsqr']<0)!=f['baseline_mask'])&f['wet']))==int(counts[first-1])
  activities.append(dict(label=row['label'],changed_wet_internal_convection_steps=int(counts.sum()),first_changed_step=first))
ice_differences={}
for a,b in [('branch-replay-plus','branch-replay-minus'),('control-2-plus-0.0003','control-2-minus-0.0003'),('control-2-plus-0.0001','control-2-minus-0.0001')]:ice_differences[a+' versus '+b]=int(np.sum(ice_masks[a][:,2:-2,2:-2]!=ice_masks[b][:,2:-2,2:-2]))
result=dict(status='passed',producer=ref(__file__),parent=ref(p),guard=ref(ROOT/'annual-tracer-increment-wind-mid-gpu-guard.json'),candidate_parent=spec['candidate_parent'],samples=rows,wind_group_diagnostics=weak,activity=activities,source_predicate_ice_pair_differences=ice_differences,isopycnal_gate_passed=True,original_large_wind_gate_passed=False,original_criteria_preserved=True,new_ocean_steps=0,decision='The remaining original0.0003/0.0001 wind pair also fails; all original scales are preserved. Early NorthAtlantic weak groups resolve at these scales, while later SouthernOcean groups fail with observed convective activity changes. A local conditioning/branch-radius and affine-observation arithmetic investigation is justified before further finite tests. No prior/fit/native reverse admission follows.')
(ROOT/'annual-tracer-increment-wind-mid-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='wind_group_diagnostics'},indent=2))
