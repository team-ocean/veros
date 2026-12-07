"""Reconcile terminal partial neutral evidence and its bounded continuation."""
import ast,copy,hashlib,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent

def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
p=root/'annual-neutral-activity-gpu/result.json';partial=json.loads(p.read_text());guard=root/'annual-neutral-activity-gpu-guard.json';assert json.loads(guard.read_text())['status']=='resource_stop'
c=root/'annual-neutral-minus-continuation-gpu/result.json';continuation=json.loads(c.read_text());assert continuation['status']=='measured';assert checked(continuation['prior_partial_report'])==p
parent=json.loads(checked(partial['parent']).read_text());scales=json.loads(checked(partial['scales']).read_text());sample=next(x for x in scales['derivative_samples'] if x['control']==1 and x['epsilon']==1e-6)
with np.load(checked(parent['linearization'])) as a:old_baseline=a['values']
with np.load(checked(sample['arrays'])) as a:old={name:a[name].copy() for name in ('plus','minus')}
rows=[];baseline_masks=baseline_nonzero=None
for report in (partial,continuation):
 checked(report['producer']);checked(report['specification']);observer=report['observer'];source=ast.parse(checked(observer['original']).read_text());original=next(x for x in source.body if isinstance(x,ast.FunctionDef) and x.name=='isoneutral_diffusion_pre');captured=ast.parse(checked(observer['source']).read_text()).body[0]
 captured.name=original.name;del captured.body[2:4];captured.body[-1].value=copy.deepcopy(original.body[-1].value)
 class Restore(ast.NodeTransformer):
  def visit_Call(self,node):
   if isinstance(node.func,ast.Name) and node.func.id=='_capture_slope':node.func.id='neutral_slope'
   return self.generic_visit(node)
 assert ast.dump(Restore().visit(captured))==ast.dump(original)
 for row in report['trajectories']:
  with np.load(checked(row['arrays'])) as a:
   size=int(sum(np.prod(shape) for shape in a['shapes']));stable=a['stable'];nonzero=a['horizontal_nonzero'];assert stable.shape[0]==360
   if baseline_masks is None:baseline_masks=stable.copy();baseline_nonzero=nonzero.copy()
   changed=np.unpackbits(stable^baseline_masks,axis=1,count=size).astype(bool);alive=np.unpackbits(nonzero|baseline_nonzero,axis=1,count=size).astype(bool);counts=changed.sum(axis=1);relevant=(changed&alive).sum(axis=1)
   assert not counts.any() and not relevant.any();assert np.array_equal(counts,row['per_step_changes']) and np.array_equal(relevant,row['per_step_relevant_changes'])
   assert np.array_equal(a['values'],old_baseline if row['label']=='baseline' else old[row['label']]);assert row['maximum_absolute_coefficient_difference']<1e-9
   rows.append(dict(label=row['label'],all360_predicates_identical=True,all_original_observations_bitwise=True,coefficient_fields_bitwise=row['all_coefficient_fields_bitwise'],maximum_reported_coefficient_absolute_error=row['maximum_absolute_coefficient_difference'],minimum_reconstructed_stable_vertical=float(np.min(a['minimum_stable_abs_vertical']))))
assert [x['label'] for x in rows]==['baseline','plus','minus'];assert continuation['neutral_activity_identical']
precision_path=root/'annual-neutral-precision-cpu/result.json';precision=json.loads(precision_path.read_text());precision_rows=[]
for row in precision['frames']:
 with np.load(checked(row['arrays'])) as a:
  measured={name[len('double_'):]:float(np.max(abs(a[name].astype(np.longdouble)-a['extended_'+name[len('double_'):]]))) for name in a.files if name.startswith('double_')}
  assert all(np.isfinite(a[name]).all() for name in a.files)
  assert measured==row['maximum_absolute_coefficient_differences'];precision_rows.append(dict(relative_step=row['relative_step'],maximum_coefficient_difference=max(measured.values()),reported_relevant_predicate_sign_differences=row['relevant_sign_differences']))
result=dict(status='passed',producer=ref(__file__),parents=[ref(p),ref(guard),ref(c),ref(root/'annual-neutral-minus-continuation-gpu-guard.json'),ref(precision_path)],coverage=rows,verified_complete_native_response_steps=1080,partial_last_reported_steps=partial['new_forward_steps'],partial_exact_final_prefix_length_recorded=False,precision_samples=precision_rows,decision='Separate neutral-source reconstruction preserves both original tiny annual responses and finds no changed predicates. Reported standalone/native coefficient differences are tiny but not bitwise, so this does not uniquely expose an original compiled intermediate. Five archived NumPy extended-arithmetic samples also retain predicate signs and tiny coefficient differences; no full annual error bound is established. Localize per-step tangent/ordinary defects next.',annual_admission_promoted=False,original_failure_preserved=True,new_ocean_steps=0)
(root/'annual-neutral-activity-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
