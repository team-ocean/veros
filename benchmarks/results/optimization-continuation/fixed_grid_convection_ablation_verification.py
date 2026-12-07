"""Reconstruct the isolated-convection diagnostic without new ocean steps."""
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent

def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
path=root/'fixed-grid-convection-ablation-gpu/result.json';r=json.loads(path.read_text());assert r['status']=='measured' and r['stage']=='complete'
spec=json.loads(checked(r['specification']).read_text());checked(r['producer']);parent=json.loads(checked(r['parent']).read_text());activity=json.loads(checked(r['activity']).read_text())
override=r['runtime_override']; original_tree=ast.parse(checked(override['original_source']).read_text());changed_tree=ast.parse(checked(override['override']).read_text())
original=next(x for x in original_tree.body if isinstance(x,ast.FunctionDef) and x.name=='set_tke_diffusivities')
changed=changed_tree.body[0];predicates=[x for x in ast.walk(changed) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='where'];assert len(predicates)==1
assert ast.dump(predicates[0].args[0])==ast.dump(ast.parse('baseline_convective_masks[vs.itt - baseline_initial_iteration]',mode='eval').body)
predicates[0].args[0]=ast.parse('vs.Nsqr[..., vs.tau] < 0.0',mode='eval').body;assert ast.dump(changed)==ast.dump(original)
with np.load(checked(override['masks'])) as archive:
 masks=archive['masks'];assert masks.dtype==bool and masks.shape[0]==30
 with np.load(checked(activity['trajectories'][0]['arrays'])) as activity_arrays:
  assert np.array_equal(masks,activity_arrays['Nsqr']<0)
assert len(r['native_baseline_replay'])==121 and all(x['bitwise'] for x in r['native_baseline_replay'])
with np.load(checked(r['linearization'])) as archive:
 baseline,tangent,target,scale=(archive[key] for key in ('profiles','tangent','reference','scale'))
 np.testing.assert_allclose(tangent,archive['original_tangent'],rtol=1e-5,atol=1e-9)
 results=[]
 for row in r['FD']:
  with np.load(checked(row['arrays'])) as pair:
   plus,minus=pair['plus'],pair['minus'];epsilon=row['epsilon'];difference=(plus-minus)/(2*epsilon)
   errors=np.linalg.norm((difference-tangent)/scale,axis=2);norms=np.linalg.norm(tangent/scale,axis=2)
   groups=errors<=1e-8+2e-3*norms
   scalar_fd=float((np.mean(((plus-target)/scale)**2)-np.mean(((minus-target)/scale)**2))/(2*epsilon))
   scalar_jvp=float(np.mean(2*(baseline-target)*tangent/scale**2));scalar_pass=bool(np.isclose(scalar_fd,scalar_jvp,rtol=2e-3,atol=1e-8))
   np.testing.assert_allclose(errors,row['group_errors'],rtol=1e-12,atol=1e-14);assert np.array_equal(groups,row['groups_pass']);assert scalar_pass==row['scalar_pass']
   np.testing.assert_allclose([scalar_fd,scalar_jvp],[row['scalar_FD'],row['scalar_JVP']],rtol=1e-12,atol=1e-14)
   results.append(dict(epsilon=epsilon,groups_pass=groups.tolist(),scalar_FD=scalar_fd,scalar_JVP=scalar_jvp,scalar_pass=scalar_pass))
sufficient=all(np.asarray(x['groups_pass']).all() and x['scalar_pass'] for x in results)
assert sufficient==r['isolated_convective_schedule_sufficient'] and not sufficient
result=dict(status='passed',producer=ref(__file__),parent=ref(path),guard=ref(root/'fixed-grid-convection-ablation-gpu-guard.json'),native_baseline_fields_bitwise=121,baseline_tangent_preserved=True,FD=results,isolated_convective_schedule_sufficient=False,decision='Convective schedule switching occurs in the original failed pair, but suppressing this feedback alone does not pass the original finite-difference gates. Preserve all failures and do not adopt the prescribed schedule as a physical remedy. Other mechanisms remain open.',new_model_steps=0,original_admission_promoted=False)
(root/'fixed-grid-convection-ablation-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
