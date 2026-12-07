from pathlib import Path
import hashlib
import json
import re

root = Path(__file__).parent
paths = [root/'public-step-finite-tests.json', root/'public-step-native-finite-tests.json']
reports = [json.loads(p.read_text()) for p in paths]
assert reports[0]['status'] == 'resource_stop' and reports[0]['stop_reason'] == 'process_memory_limit'
assert reports[1]['status'] == 'passed' and reports[1]['returncode'] == 0
for key in ('source_sha256', 'versions', 'native_extensions', 'runtime', 'cpu_affinity'):
    assert reports[0]['provenance'][key] == reports[1]['provenance'][key], key
assert reports[0]['test_source_sha256'] == reports[1]['test_source_sha256']
logs = [p.with_suffix('.log').read_text() for p in paths]
expected_count = int(re.search(r'collected (\d+) items', logs[0]).group(1))
expected = set(re.findall(r'^(test/\S+) ', logs[0], re.M))
passed = [set(re.findall(r'^(test/\S+) PASSED', log, re.M)) for log in logs]
expected |= set(re.findall(r'^(test/\S+) ', logs[1], re.M))
assert expected_count == len(expected) == 24
assert expected == set.union(*passed)
assert all(not re.search(r'^(test/\S+) (FAILED|ERROR)', log, re.M) for log in logs)
batches = []
for path, report, nodes in zip(paths, reports, passed):
    log = path.with_suffix('.log')
    batches.append(dict(report=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()), log=dict(path=str(log), sha256=hashlib.sha256(log.read_bytes()).hexdigest()), status=report['status'], tests_passed=len(nodes), resource_budget=report['resource_budget']))
result = dict(status='passed', tests_passed=24, passed_tests=sorted(expected), execution='22 tests pass before the process memory limit; both remaining native tests pass in a fresh process.', batches=batches, provenance=reports[0]['provenance'], test_source_sha256=reports[0]['test_source_sha256'], test_source_snapshot=reports[0]['test_source_snapshot'], test_source_snapshot_sha256=reports[0]['test_source_snapshot_sha256'], aggregation_source_snapshot=str(Path(__file__)), aggregation_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(root/'public-step-finite-tests-aggregate.json').write_text(json.dumps(result, indent=2)+'\n')
print(dict(status=result['status'], tests_passed=24, batch_passes=[len(s) for s in passed]))
