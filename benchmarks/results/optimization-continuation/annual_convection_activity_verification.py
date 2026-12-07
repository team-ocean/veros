"""Verify the annual activity exclusion from packed masks and saved observations."""
import hashlib,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent

def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
path=root/'annual-convection-activity-gpu/result.json';r=json.loads(path.read_text());assert r['status']=='measured' and r['stage']=='complete'
spec=json.loads(checked(r['specification']).read_text());checked(r['producer']);parent=json.loads(checked(r['parent']).read_text());scales=json.loads(checked(r['scales']).read_text())
sample=next(x for x in scales['derivative_samples'] if x['control']==1 and x['epsilon']==1e-6)
with np.load(checked(parent['linearization'])) as a:baseline_values=a['values']
with np.load(checked(sample['arrays'])) as a:original={name:a[name].copy() for name in ('plus','minus')}
rows=[];baseline_masks=None
with np.load(checked(r['baseline_streamed_Nsqr'])) as frames:
 for row in r['trajectories']:
  with np.load(checked(row['arrays'])) as a:
   shape=tuple(a['predicate_shape']);wet=a['wet_maskW'];packed=a['packed_full_predicates'];assert packed.shape[0]==360
   masks=np.unpackbits(packed,axis=1,count=int(np.prod(shape))).reshape((360,)+shape).astype(bool)
   if row['label']=='baseline':
    baseline_masks=masks
    for step in range(360):
     nsqr=frames[f'step-{step:03d}'];assert np.array_equal(masks[step],nsqr<0)
     measured=float(np.min(abs(nsqr[2:-2,2:-2,:-1][wet[2:-2,2:-2,:-1]])))
     assert measured==a['minimum_absolute_wet_internal_Nsqr'][step]
   changed=(masks!=baseline_masks)&wet[None]
   counts=changed[:,2:-2,2:-2,:-1].sum(axis=(1,2,3));assert not counts.any()
   assert np.array_equal(counts,row['per_step_changed_internal_interfaces'])
   for step in range(360):
    expected=np.where(masks[step],1.,row['background_kappaH'])
    assert hashlib.sha256(expected.tobytes()).hexdigest()==a['actual_coefficient_sha256'][step]
   expected=baseline_values if row['label']=='baseline' else original[row['label']]
   assert np.array_equal(a['values'],expected)
   assert row['all_coefficients_bitwise'] and row['values_bitwise']
   rows.append(dict(label=row['label'],changed_wet_internal_interface_steps=int(counts.sum()),all360_coefficients_reconstructed=True,original_response_bitwise=True,minimum_absolute_wet_internal_Nsqr=float(np.min(a['minimum_absolute_wet_internal_Nsqr']))))
assert r['convective_activity_identical'] and r['new_forward_steps']==1080
result=dict(status='passed',producer=ref(__file__),parent=ref(path),guard=ref(root/'annual-convection-activity-gpu-guard.json'),source_compatibility=spec['source_compatibility'],trajectories=rows,decision='Convective activity switching is excluded for the original annual vertical +/-1e-6 pair. Its saved failed Taylor remainder is unchanged. Investigate independent numerical error or conditioning before inference; this result does not settle larger scales or isopycnal-control failures.',original_Taylor_gate_unchanged=True,annual_admission_promoted=False,new_ocean_steps=0)
(root/'annual-convection-activity-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
