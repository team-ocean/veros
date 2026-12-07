"""Archive and reconcile the next evidence slice without outcome promotion."""
import hashlib,json,re,shutil
from pathlib import Path
root=Path(__file__).resolve().parent;repo=root.parents[2];archive=root/'goal-campaign-oct27-v2-archives'
def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def copy(path,label):
 path=Path(path);destination=archive/label;assert not destination.exists();shutil.copyfile(path,destination);return dict(observed_path=str(path.resolve()),archive=ref(destination))
paper=repo/'doc/paper/veros-experiment-evidence.json';index=json.loads(paper.read_text());previous=json.loads((root/'goal-campaign-oct27-reconciliation.json').read_text());assert ref(archive/'prior-veros-experiment-evidence.json')['sha256']==previous['paper_index']['sha256']
old=[*index['supporting_json_evidence']]
for case in index['cases']:old.extend([case['selected_primary_report'],*case['linked_per_cell_json_evidence']])
for item in old:assert ref(repo/item['path'])['sha256']==item['sha256'],item['path']
selected=['annual-neutral-activity-verification.json','annual-local-defect-verification.json','annual-frozen-step-verification.json','annual-curvature-range-verification.json','annual-eos-derivative-precision-verification.json','annual-neutral-sampled-branches-verification.json','annual-cpu-curvature-verification.json']
optional=['annual-eos-anomaly-verification.json','passage-smooth-front-verification.json']
selected.extend(name for name in optional if (root/name).exists())
existing={str((repo/x['path']).resolve()) for x in index['supporting_json_evidence']};evidence=[]
for name in selected:
 item=ref(root/name);value=json.loads((root/name).read_text());assert value['status'] in ('passed','verified');evidence.append(item)
 if item['path'] not in existing:index['supporting_json_evidence'].append(dict(path=str(Path(item['path']).relative_to(repo)),sha256=item['sha256']))
index['scope'].append('A second October27–28 prerequisite slice independently verifies complete annual predicate reconstruction, time-localized and frozen-step derivatives, a failed full-annual smaller-range hypothesis, and sampled EOS derivative arithmetic. Subsequent candidate results retain their own numerical/scientific decisions. Every original matrix classification and failed acceptance criterion remains unchanged.')
assert index['original_inventory_counts']==previous['original_inventory_counts'] and index['draft_classification_counts']==previous['draft_classification_counts'];paper.write_text(json.dumps(index,indent=2)+'\n')
guards=['annual-neutral-activity-gpu-guard.json','annual-neutral-minus-continuation-gpu-guard.json','annual-neutral-precision-cpu-guard.json','annual-local-defect-gpu-guard.json','annual-local-defect-v2-gpu-guard.json','annual-frozen-step-gpu-guard.json','annual-curvature-range-gpu-guard.json','annual-eos-derivative-precision-cpu-guard.json','annual-eos-anomaly-gpu-guard.json','annual-eos-anomaly-v2-gpu-guard.json','annual-neutral-sampled-branches-initial-attempt-guard.json','annual-neutral-sampled-branches-cpu-guard.json','annual-cpu-backend-gpu-guard.json','annual-cpu-backend-v2-cpu-guard.json','annual-cpu-curvature-cpu-guard.json']
if (root/'passage-smooth-front-gpu-guard.json').exists():guards.append('passage-smooth-front-gpu-guard.json')
workers=[]
for name in guards:
 path=root/name;value=json.loads(path.read_text());assert 'resource_budget' in value;workers.append(dict(report=ref(path),budget=value['resource_budget'],status=value.get('status','guard_completed'),returncode=value.get('returncode',0)))
documents=[]
for relative in ('doc/design/optimization-implementation-plan.md','doc/design/optimization-completion-gates.md','doc/design/optimization-goal-ledger.md','doc/design/optimization-capabilities.md','doc/design/optimization-handoff.md','doc/paper/veros-experiments.md','doc/paper/veros-experiment-evidence.json'):
 documents.append(copy(repo/relative,relative.replace('/','__')))
ledger=(repo/'doc/design/optimization-goal-ledger.md').read_text();ids=re.findall(r'^\| ([A-Z]+\d+[ab]?) \|',ledger,re.M);assert len(ids)==len(set(ids))==44
output=root/'goal-campaign-oct27-v2-reconciliation.json';assert not output.exists()
result=dict(status='reconciled',producer=ref(__file__),previous_campaign=ref(root/'goal-campaign-oct27-reconciliation.json'),prior_index_archive=ref(archive/'prior-veros-experiment-evidence.json'),prior_paper_references_verified=len(old),evidence=evidence,original_inventory_counts=index['original_inventory_counts'],draft_classification_counts=index['draft_classification_counts'],original_matrix_outcomes_unchanged=True,ledger_commitments=len(ids),workers=workers,new_guarded_worker_seconds=sum(x['budget']['seconds'] for x in workers),maximum_sampled_worker_RSS_mib=max(x['budget']['sampled_peak_process_tree_mib'] for x in workers),cost_scope='Only this list of additional guards, including resource stops and failed source/driver admissions. Excludes previous campaign1064.55s, historical80.05h, unguarded saved-array analysis and agent reasoning. This is neither GPU-hours nor total elapsed project time.',documents=documents,goal_complete=False,decision='Retain original outcomes and acceptance criteria. Completed negative numerical hypothesis tests do not resolve the annual/grid derivative gates or complete the whole plan. Continue the next admitted independent work.')
output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('status','prior_paper_references_verified','ledger_commitments','new_guarded_worker_seconds','maximum_sampled_worker_RSS_mib','goal_complete')},indent=2))
