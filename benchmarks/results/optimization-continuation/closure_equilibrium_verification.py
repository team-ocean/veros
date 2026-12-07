"""Verify the complete case and reject damaged copies without ocean reruns."""

from pathlib import Path
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import time

from benchmarks.ad_demos.baseline import configure
configure('cpu')
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.triage import verify_equilibrium_closure

root = Path(__file__).parent
output = root / 'closure-equilibrium-verification.json'
assert not output.exists()
started = time.perf_counter()
case = root / 'closure-equilibrium-current/result.json'
certificate = root / 'fine-spectrum-certificate.json'
original = json.loads(case.read_text())
results_root = root.parent
verification = verify_equilibrium_closure(results_root, case.resolve(), certificate.resolve())
assert verification['valid']

def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def change(report, damage):
    if damage == 'running': report['status'] = 'running'
    elif damage == 'missing_completion': report.pop('completed_case')
    elif damage == 'missing_check': report['checks'].pop()
    elif damage == 'numeric_failure': report['checks'][1]['passed'] = False
    elif damage == 'false_green': report['status'] = 'passed'
    elif damage == 'wrong_setup': report['config']['setup'] = 'global_4deg'
    elif damage == 'wrong_grid': report['metrics']['grid_shape'] = [4, 5, 2]
    elif damage == 'source_archive': report['provenance']['source_sha256']['veros/adjustment.py'] = 'changed'
    elif damage == 'runtime': report['provenance']['runtime']['device'] = 'gpu'
    elif damage == 'native_link': report['native_verification']['sha256'] = 'changed'
    elif damage == 'matrix_link': report['matrix_parent']['sha256'] = 'changed'
    elif damage == 'dataset': report['metrics']['refined_reference']['sha256'] = 'changed'
    elif damage == 'operator_drift': report['provider_audits'][0]['holdouts'][0]['relative_error'] = 1e-4
    elif damage == 'missing_mode': report['provider_audits'][0]['matched_eigenpairs'].pop()
    elif damage == 'unresolved_mode': report['provider_audits'][0]['matched_eigenpairs'][0]['native_residual'] = 0.1
    elif damage == 'sensitivity': report['metrics']['refined_reference']['adjusted_responses'][0]['sensitivity_residual'] = 1
    elif damage == 'unstable_reference': report['metrics']['refined_reference']['adjusted_responses'][0]['spectral_radius'] = 1.1
    elif damage == 'different_spectrum': report['provider_audits'][0]['full_spectrum']['sha256'] = 'changed'
    else: raise AssertionError(damage)

rejected = []
with tempfile.TemporaryDirectory(prefix='veros-closure-audit-') as temporary:
    path = Path(temporary) / 'case.json'
    for damage in ('running', 'missing_completion', 'missing_check', 'numeric_failure', 'false_green',
                   'wrong_setup', 'wrong_grid', 'source_archive', 'runtime', 'native_link', 'matrix_link',
                   'dataset', 'operator_drift', 'missing_mode', 'unresolved_mode', 'sensitivity',
                   'unstable_reference', 'different_spectrum'):
        modified = copy.deepcopy(original)
        change(modified, damage)
        path.write_text(json.dumps(modified))
        assert not verify_equilibrium_closure(results_root, path, certificate.resolve())['valid'], damage
        rejected.append(damage)
command = [sys.executable, '-m', 'pytest', '-q', 'test/ad_triage_test.py']
completed = subprocess.run(command, text=True, capture_output=True)
log = root / 'closure-equilibrium-verification-pytest.txt'
log.write_text(completed.stdout + completed.stderr)
assert completed.returncode == 0, completed.stdout + completed.stderr
report = dict(status='passed', producer=reference(Path(__file__)), case=reference(case), certificate=reference(certificate),
              verification=verification, rejected_damaged_copies=rejected,
              original_failed_checks=[check for check in original['checks'] if not check['passed']],
              pytest_command=command, pytest_exit_code=completed.returncode, pytest_output=reference(log),
              audit_source=reference(Path('benchmarks/ad_demos/triage.py')),
              test_source=reference(Path('test/ad_triage_test.py')),
              provenance=collect(original['config'], source_directory=root/'closure-equilibrium-verification-sources'),
              new_ocean_operator_calls=0, seconds=time.perf_counter()-started)
output.write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(dict(status=report['status'], seconds=report['seconds'], rejected=len(rejected),
                      failed_checks=report['original_failed_checks'], pytest=completed.stdout.strip())))
