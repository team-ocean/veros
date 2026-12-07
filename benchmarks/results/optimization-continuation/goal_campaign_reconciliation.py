"""Reconcile new prerequisite evidence without promoting original matrix outcomes."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent;repo=root.parents[2]
def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
paper=repo/'doc/paper/veros-experiment-evidence.json';index=json.loads(paper.read_text());old_refs=list(index['supporting_json_evidence'])
for case in index['cases']:old_refs.extend([case['selected_primary_report'],*case['linked_per_cell_json_evidence']])
for item in old_refs:assert ref(item['path'])['sha256']==item['sha256'],item['path']
selected=['passage-stratified-rest-verification.json','passage-pressure-verification.json','passage-resolution-diagnosis.json','passage-resolution-axes-verification.json','fixed-grid-convection-activity-verification.json','fixed-grid-convection-ablation-verification.json','response_floor_saved_diagnosis.json','annual-convection-activity-verification.json','annual-pressure-lu-verification.json','annual-ice-activity-verification.json','annual-forward-opt0-verification.json','energy-limited-column-verification.json']
# A terminal neutral reconstruction may be added by a later campaign revision.
evidence=[ref(root/name) for name in selected]
existing={str(Path(item['path']).resolve()) for item in index['supporting_json_evidence']}
for item in evidence:
 if item['path'] not in existing:
  index['supporting_json_evidence'].append(dict(path=str(Path(item['path']).relative_to(repo)),sha256=item['sha256']))
paper.write_text(json.dumps(index,indent=2)+'\n')
guards=['passage-stratified-rest-initial-attempt-guard.json','passage-stratified-rest-second-attempt-guard.json','passage-stratified-rest-gpu-guard.json','passage-pressure-analytical-tests.json','passage-pressure-study-v3-gpu-guard.json','fixed-grid-convection-activity-gpu-guard.json','fixed-grid-convection-ablation-gpu-guard.json','annual-convection-activity-initial-attempt-guard.json','annual-convection-activity-gpu-guard.json','energy-limited-column-validation/tests.json','energy-limited-column-validation/cases.json','annual-pressure-lu-gpu-guard.json','annual-ice-activity-gpu-guard.json','passage-resolution-axes-gpu-guard.json','annual-forward-opt0-gpu-guard.json']
workers=[]
for name in guards:
 p=root/name;value=json.loads(p.read_text());assert 'resource_budget' in value;workers.append(dict(report=ref(p),budget=value['resource_budget'],status=value.get('status','guard_completed'),returncode=value.get('returncode',0)))
output=root/'goal-campaign-oct27-reconciliation.json';assert not output.exists()
result=dict(status='reconciled',producer=ref(__file__),evidence=evidence,paper_index=ref(paper),prior_paper_references_verified=len(old_refs),original_inventory_counts=index['original_inventory_counts'],draft_classification_counts=index['draft_classification_counts'],original_matrix_outcomes_unchanged=True,new_targeted_tests=18,workers=workers,new_guarded_worker_seconds=sum(x['budget']['seconds'] for x in workers),maximum_sampled_worker_RSS_mib=max(x['budget']['sampled_peak_process_tree_mib'] for x in workers),cost_scope='Only explicitly listed new workers, including failed driver/source admissions. Excludes unguarded analysis, agent reasoning and historical80.05h inventory. Sum is neither GPU-hours nor elapsed project time.',goal_complete=False,capability_scope='Research prerequisites and discriminating numerical results. Original unresolved annual/decadal/geometry/global-response gates remain open. A passed reconstruction preserves failed experimental criteria.',documents=[ref(repo/'doc/design'/name) for name in ('optimization-implementation-plan.md','optimization-completion-gates.md','optimization-goal-ledger.md')])
output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('status','prior_paper_references_verified','new_guarded_worker_seconds','maximum_sampled_worker_RSS_mib','goal_complete')},indent=2))
