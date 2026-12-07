"""Reconcile immutable evidence and unique guarded costs without changing classifications."""

import hashlib
import json
from pathlib import Path
import re
import shutil
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
SPEC_PATH = ROOT / 'goal-campaign-oct31-continuation-reconciliation-specification-v1.json'
OUTPUT = ROOT / 'goal-campaign-oct31-continuation-reconciliation-v1.json'
ARCHIVE = ROOT / 'goal-campaign-oct31-continuation-reconciliation-v1-archives'
INDEX_PATH = REPO / 'doc/paper/veros-experiment-evidence.json'


def ref(path):
    path = Path(path).resolve()
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            value.update(block)
    return dict(path=str(path), sha256=value.hexdigest())


def checked(item):
    path = Path(item['path'])
    if not path.is_absolute():
        path = REPO / path
    assert ref(path)['sha256'] == item['sha256'], str(path)
    return path


def nested_references(value):
    if isinstance(value, dict):
        if 'path' in value and 'sha256' in value and isinstance(value['path'], str):
            yield value
        for child in value.values():
            yield from nested_references(child)
    elif isinstance(value, list):
        for child in value:
            yield from nested_references(child)


def main():
    started = time.perf_counter()
    assert not OUTPUT.exists() and not ARCHIVE.exists()
    spec = json.loads(SPEC_PATH.read_text())
    checked(spec['producer'])
    for item in spec['frozen_inputs']:
        checked(item)
    previous = json.loads(checked(spec['previous_campaign']).read_text())
    # Prior audits remain immutable. Only archive paths must retain old document bytes.
    prior_campaigns, counted_guards, historical_documents = [], set(), []
    current_path = checked(spec['previous_campaign'])
    while True:
        current = json.loads(current_path.read_text())
        prior_campaigns.append(ref(current_path))
        for worker in current.get('workers', []):
            counted_guards.add(str(checked(worker['report']).resolve()))
        for document in current.get('documents', []):
            if 'archive' in document:
                checked(document['archive'])
            else:
                historical_documents.append(document)
        if 'previous_campaign' not in current:
            break
        current_path = checked(current['previous_campaign'])
    index = json.loads(checked(spec['initial_index']).read_text())
    references = list(index['supporting_json_evidence'])
    for case in index['cases']:
        references.extend([case['selected_primary_report'], *case['linked_per_cell_json_evidence']])
    for item in references:
        checked(item)
    require_cases = json.loads(json.dumps(index['cases']))
    original_counts, classifications = index['original_inventory_counts'], index['draft_classification_counts']
    assert original_counts == previous['original_inventory_counts']
    assert classifications == previous['draft_classification_counts']
    ledger = checked(spec['ledger']).read_text()
    ids = re.findall(r'^\| ([A-Z]+\d+[ab]?) \|', ledger, re.M)
    assert len(ids) == len(set(ids)) == 44
    evidence, all_bound = [], {}
    for item in spec['evidence']:
        path = checked(item['report'])
        report = json.loads(path.read_text())
        assert report['status'] == item['required_status'], str(path)
        if item['role'] == 'independent_saved_verification':
            assert report['status'] in ('passed', 'verified', 'verified_saved_operator')
        for linked in nested_references(report):
            linked_path = checked(linked)
            all_bound[str(linked_path.resolve())] = ref(linked_path)
        evidence.append(dict(report=ref(path), report_status=report['status'], role=item['role']))
    failures = []
    for item in spec['preserved_failed_attempts']:
        path = checked(item['report'])
        report = json.loads(path.read_text())
        failures.append(dict(report=ref(path), recorded_status=report.get('status'), explanation=item['explanation']))
    workers, guard_paths, guard_digests = [], set(), set()
    for item in spec['guards']:
        path = checked(item['report'])
        assert str(path.resolve()) not in counted_guards, str(path)
        assert str(path.resolve()) not in guard_paths
        assert item['report']['sha256'] not in guard_digests
        guard_paths.add(str(path.resolve()))
        guard_digests.add(item['report']['sha256'])
        value = json.loads(path.read_text())
        budget = value['resource_budget']
        assert budget['seconds'] >= 0 and budget['sampled_peak_process_tree_mib'] >= 0
        workers.append(dict(report=ref(path), category=item['category'], budget=budget,
            guard_status=value.get('status', 'guard_completed'), returncode=value.get('returncode', 0)))
    # Finish every validation before creating the archive or mutating the index.
    assert ref(INDEX_PATH) == spec['initial_index']
    ARCHIVE.mkdir()
    archive_before = ARCHIVE / 'veros-experiment-evidence-before.json'
    shutil.copyfile(INDEX_PATH, archive_before)
    assert ref(archive_before)['sha256'] == spec['initial_index']['sha256']
    ledger_archive = ARCHIVE / 'optimization-goal-ledger-observed.md'
    shutil.copyfile(checked(spec['ledger']), ledger_archive)
    existing = {item['path']: item['sha256'] for item in index['supporting_json_evidence']}
    added = []
    for item in evidence:
        path = Path(item['report']['path'])
        relative = str(path.relative_to(REPO))
        if relative in existing:
            assert existing[relative] == item['report']['sha256']
        else:
            entry = dict(path=relative, sha256=item['report']['sha256'])
            index['supporting_json_evidence'].append(entry)
            existing[relative] = entry['sha256']
            added.append(entry)
    index['scope'].append(spec['index_scope'])
    assert index['cases'] == require_cases
    assert index['original_inventory_counts'] == original_counts
    assert index['draft_classification_counts'] == classifications
    INDEX_PATH.write_text(json.dumps(index, indent=2) + '\n')
    after = ARCHIVE / 'veros-experiment-evidence-after.json'
    shutil.copyfile(INDEX_PATH, after)
    assert ref(after)['sha256'] == ref(INDEX_PATH)['sha256']
    for item in index['supporting_json_evidence']:
        checked(item)
    category_costs = {}
    for worker in workers:
        category = worker['category']
        category_costs[category] = category_costs.get(category, 0) + worker['budget']['seconds']
    result = dict(status='reconciled', producer=ref(__file__), specification=ref(SPEC_PATH),
        previous_campaign=spec['previous_campaign'], prior_campaigns_verified=prior_campaigns,
        initial_attempt=spec['initial_attempt'], historical_editable_document_references=historical_documents,
        prior_paper_references_verified=len(references), directly_linked_new_report_hashes_verified=len(all_bound),
        initial_index=spec['initial_index'], prior_index_archive=ref(archive_before), post_index_archive=ref(after),
        current_index=ref(INDEX_PATH), ledger_observed=ref(ledger_archive), ledger_commitments=len(ids),
        original_inventory_counts=original_counts, draft_classification_counts=classifications,
        matrix_case_count=len(index['cases']), all_original_case_records_unchanged=index['cases'] == require_cases,
        original_matrix_outcomes_unchanged=True, evidence=evidence, supporting_evidence_added=added,
        preserved_failed_attempts=failures, workers=workers, unique_additional_guard_count=len(workers),
        new_guarded_worker_seconds=sum(worker['budget']['seconds'] for worker in workers),
        guarded_worker_seconds_by_category=category_costs,
        maximum_sampled_worker_RSS_mib=max(worker['budget']['sampled_peak_process_tree_mib'] for worker in workers),
        cost_scope=spec['cost_scope'], new_model_steps=0, new_AD_calls=0, new_GPU_calls=0,
        audit_seconds=time.perf_counter() - started, goal_complete=False,
        decision='Continue the single active goal. Narrow verified prerequisites, finite candidates, negative scientific outcomes and saved recoveries preserve every original failure and do not complete the plan.')
    OUTPUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key:result[key] for key in ('status','prior_paper_references_verified','ledger_commitments','matrix_case_count','unique_additional_guard_count','new_guarded_worker_seconds','maximum_sampled_worker_RSS_mib','audit_seconds','goal_complete')},indent=2))


if __name__ == '__main__':
    main()
