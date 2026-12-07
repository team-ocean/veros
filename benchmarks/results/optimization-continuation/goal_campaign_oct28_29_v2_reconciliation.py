"""Freeze this evidence slice while preserving original outcomes and open gates."""
import hashlib
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
ARCHIVE = ROOT / 'goal-campaign-oct28-archives'
OUTPUT = ROOT / 'goal-campaign-oct28-29-reconciliation.json'
assert not OUTPUT.exists()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def snapshot(path):
    destination = ARCHIVE / str(path.relative_to(REPO)).replace('/', '__')
    assert not destination.exists()
    shutil.copyfile(path, destination)
    return dict(observed_path=str(path), archive=ref(destination))


previous_path = ROOT / 'goal-campaign-oct27-v2-reconciliation.json'
previous = json.loads(previous_path.read_text())
prior = ARCHIVE / 'prior-veros-experiment-evidence.json'
previous_index = next(x for x in previous['documents']
                      if x['observed_path'].endswith('veros-experiment-evidence.json'))
assert ref(prior)['sha256'] == previous_index['archive']['sha256']
paper_path = REPO / 'doc/paper/veros-experiment-evidence.json'
index = json.loads(paper_path.read_text())
references = list(index['supporting_json_evidence'])
for case in index['cases']:
    references.extend([case['selected_primary_report'], *case['linked_per_cell_json_evidence']])
for item in references:
    assert ref(REPO / item['path'])['sha256'] == item['sha256'], item['path']
names = [
    'tracer-increment-preflight-verification.json', 'annual-tracer-increment-verification.json',
    'annual-tracer-increment-controls-verification.json', 'annual-tracer-increment-wind-verification.json',
    'annual-tracer-increment-wind-mid-verification.json', 'annual-wind-conditioning-verification.json',
    'annual-wind-centered-saved-reconstruction/result.json', 'annual-salt-advection-verification.json',
    'tracer-advection-centering-v1-cpu/result.json', 'native-finite-energy-primal-v1-verification.json',
    'native-finite-energy-derivatives-v1-saved-verification.json',
    'native-finite-energy-corner-v1-verification.json', 'native-finite-energy-timescales-v1.json',
    'passage-smooth-transport-diagnosis.json', 'passage-terminal-force-partition-v2.json',
    'fixed-grid-saved-activity-diagnosis-v2.json',
]
existing = {item['path'] for item in index['supporting_json_evidence']}
evidence = []
for name in names:
    path = ROOT / name
    item = ref(path)
    result = json.loads(path.read_text())
    assert result['status'] in ('passed', 'verified', 'measured', 'reconstructed', 'diagnosed', 'verified_completed_slice')
    evidence.append(dict(**item, report_status=result['status']))
    relative = str(path.relative_to(REPO))
    if relative not in existing:
        index['supporting_json_evidence'].append(dict(path=relative, sha256=item['sha256']))
index['scope'].append(
    'The October28–29 slice verifies native tracer increment precision and selected vertical/isopycnal annual gates, '
    'while retaining failed wind, larger active-set, affine-projection and salinity-advection hypotheses. '
    'Separate native finite-bank primal, strict-branch products and finite-corner checks pass in a flat linear-EOS '
    'research tile; tiny-bank energy precision and temporal/active-boundary adequacy remain limited. '
    'Saved grid-input and passage force decompositions narrow unresolved investigations. '
    'Every original matrix classification, failure, physical noise model and acceptance criterion is preserved.')
assert index['original_inventory_counts'] == previous['original_inventory_counts']
assert index['draft_classification_counts'] == previous['draft_classification_counts']
paper_path.write_text(json.dumps(index, indent=2) + '\n')

guards = [
    'tracer-increment-preflight-cpu-guard.json', 'tracer-increment-preflight-v2-cpu-guard.json',
    'annual-tracer-increment-gpu-guard.json', 'annual-tracer-increment-controls-gpu-guard.json',
    'annual-tracer-increment-wind-gpu-guard.json', 'annual-tracer-increment-wind-mid-gpu-guard.json',
    'annual-wind-conditioning-gpu-guard.json', 'annual-wind-centered-gpu-guard.json',
    'annual-wind-centered-saved-reconstruction-guard.json', 'annual-salt-advection-gpu-guard.json',
    'tracer-advection-centering-v1-cpu-guard.json', 'native-finite-energy-primal-v1-cpu-guard.json',
    'native-finite-energy-derivatives-v1-cpu-guard.json',
    'native-finite-energy-derivatives-v1-saved-verification-guard.json',
    'native-finite-energy-corner-v1-cpu-guard.json',
    'native-finite-energy-corner-timescales-v1-guard.json',
    'passage-smooth-transport-diagnosis-guard.json', 'passage-terminal-force-partition-v2-guard.json',
    'fixed-grid-saved-activity-diagnosis-guard.json', 'fixed-grid-saved-activity-diagnosis-v2-guard.json',
]
workers = []
for name in guards:
    path = ROOT / name
    value = json.loads(path.read_text())
    assert 'resource_budget' in value
    workers.append(dict(report=ref(path), budget=value['resource_budget'],
                        guard_status=value.get('status', 'guard_completed'),
                        returncode=value.get('returncode', 0)))
documents = [snapshot(REPO / name) for name in (
    'doc/design/optimization-implementation-plan.md', 'doc/design/optimization-completion-gates.md',
    'doc/design/optimization-goal-ledger.md', 'doc/design/optimization-capabilities.md',
    'doc/design/optimization-handoff.md', 'doc/design/neutral-tke-formulation-decision.md',
    'doc/design/optimization-continuation.md', 'doc/paper/veros-experiments.md',
    'doc/paper/differentiable-ocean.md', 'doc/paper/veros-experiment-evidence.json',
)]
ledger = (REPO / 'doc/design/optimization-goal-ledger.md').read_text()
ids = re.findall(r'^\| ([A-Z]+\d+[ab]?) \|', ledger, re.M)
assert len(ids) == len(set(ids)) == 44
result = dict(
    status='reconciled', producer=ref(__file__), initial_attempt=ref(ROOT / 'goal-campaign-oct28-29-reconciliation-initial-attempt.json'), previous_campaign=ref(previous_path),
    prior_index_archive=ref(prior), prior_paper_references_verified=len(references), evidence=evidence,
    original_inventory_counts=index['original_inventory_counts'],
    draft_classification_counts=index['draft_classification_counts'],
    original_matrix_outcomes_unchanged=True, ledger_commitments=len(ids), workers=workers,
    new_guarded_worker_seconds=sum(x['budget']['seconds'] for x in workers),
    maximum_sampled_worker_RSS_mib=max(x['budget']['sampled_peak_process_tree_mib'] for x in workers),
    cost_scope='Only these additional terminal guards, including failed source/driver admissions. '
               'Excludes previous audits, historical80.05h, unguarded saved-array analysis and agent reasoning. '
               'Neither GPU-hours nor total project elapsed time. Later queued studies need a new slice.',
    documents=documents, goal_complete=False,
    decision='Continue unresolved numerical and physical gates. Successful narrow prerequisites and '
             'completed negative hypotheses do not complete the implementation/research plan.')
OUTPUT.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: result[k] for k in ('status', 'prior_paper_references_verified', 'ledger_commitments',
                                      'new_guarded_worker_seconds', 'maximum_sampled_worker_RSS_mib',
                                      'goal_complete')}, indent=2))
