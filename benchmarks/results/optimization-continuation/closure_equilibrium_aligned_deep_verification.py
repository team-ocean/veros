"""Verify the complete case and reject damaged copies without ocean reruns."""

from pathlib import Path
import copy
import ast
import zipfile
import numpy as np
import hashlib
import json
import subprocess
import sys
import tempfile
import time

from benchmarks.ad_demos.baseline import configure
configure('cpu')
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.triage import verify_aligned_equilibrium_closure

root = Path(__file__).parent
output = root / 'closure-equilibrium-aligned-deep-verification.json'
assert not output.exists()
started = time.perf_counter()
case = root / 'closure-equilibrium-aligned-resume/result.json'
certificate = root / 'aligned-fine-density-spectrum-certificate.json'
original = json.loads(case.read_text())
results_root = root.parent
verification = verify_aligned_equilibrium_closure(results_root, case.resolve(), certificate.resolve())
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
    elif damage == 'scientific_false_green':
        report['status'] = 'passed'
        for item in report['checks']: item['passed'] = True
    elif damage == 'derivative': report['metrics']['gradient_audits'][0]['derivative'] *= 2
    elif damage == 'derivative_scales': report['metrics']['gradient_audits'][0]['samples'][0]['epsilon'] = 0.02
    elif damage == 'taylor':
        audit = report['metrics']['gradient_audits'][0]
        for sample in audit['samples']:
            epsilon = sample['epsilon']
            sample['plus'] = audit['value'] + epsilon * audit['derivative'] + 0.01 * epsilon
            sample['minus'] = audit['value'] - epsilon * audit['derivative'] + 0.01 * epsilon
    elif damage == 'solver_tolerance': report['metrics']['closure_optimizer']['gradient_tolerance'] = 1e-5
    elif damage == 'selected_branch_missing': report['metrics']['adjusted_state_audits'].clear()
    elif damage == 'fine_state_gate': report['metrics']['refined_reference']['adjusted_responses'][0]['residual'] = 1.1e-12
    elif damage == 'shifted_geometry':
        target = report['metrics']['refined_reference']
        with np.load(target['dataset']) as data: arrays = {name: data[name] for name in data.files}
        for name in ('fine_xt', 'fine_xu'): arrays[name] += 1e4
        path = Path(temporary) / 'shifted-dataset.npz'
        np.savez_compressed(path, **arrays)
        target.update(dataset=str(path), sha256=reference(path)['sha256'])
    elif damage == 'prefix': report['checks'][0]['detail'] = None
    elif damage == 'parent_link': report['parent_report']['sha256'] = 'changed'
    elif damage == 'probe_link': report['taylor_probe']['sha256'] = 'changed'
    elif damage == 'retained_count': report['retained_check_count'] -= 1
    elif damage == 'fitted_weights': report['metrics']['tendency_weights'][0] += 0.1
    elif damage == 'probe_sample': report['metrics']['gradient_audits'][-1]['samples'][-1]['plus'] += 1e-5
    elif damage == 'probe_primal':
        probe = json.loads(Path(report['taylor_probe']['path']).read_text())
        probe['value'] += 1e-8
        path = Path(temporary) / 'probe.json'
        path.write_text(json.dumps(probe))
        report['taylor_probe'] = reference(path)
    elif damage in ('changed_program', 'changed_response_map', 'probe_physics'):
        owner = report
        if damage == 'probe_physics': owner = json.loads(Path(report['taylor_probe']['path']).read_text())
        source_name = 'benchmarks/ad_demos/research.py' if damage == 'changed_program' else ('benchmarks/ad_demos/responses.py' if damage == 'changed_response_map' else 'veros/core/density/gsw.py')
        target = Path(temporary) / (damage + '.zip')
        with zipfile.ZipFile(owner['provenance']['source_snapshot']) as before, zipfile.ZipFile(target, 'w') as after:
            for name in before.namelist():
                raw = before.read(name)
                if name == source_name:
                    if damage == 'probe_physics': raw += b'\n# changed native source\n'
                    else:
                        tree = ast.parse(raw)
                        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'mean_feature') if damage == 'changed_program' else next(n for n in next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Response').body if isinstance(n, ast.FunctionDef) and n.name == 'full')
                        result = next(n for n in function.body if isinstance(n, ast.Return))
                        result.value = ast.BinOp(left=result.value, op=ast.Mult(), right=ast.Constant(value=2))
                        ast.fix_missing_locations(tree)
                        raw = ast.unparse(tree).encode()
                    owner['provenance']['source_sha256'][name] = hashlib.sha256(raw).hexdigest()
                after.writestr(name, raw)
        owner['provenance']['source_snapshot'] = str(target)
        if damage == 'probe_physics':
            target = Path(temporary) / 'probe-physics.json'
            target.write_text(json.dumps(owner))
            report['taylor_probe'] = reference(target)
    else: raise AssertionError(damage)

rejected = []
with tempfile.TemporaryDirectory(prefix='veros-closure-audit-') as temporary:
    path = Path(temporary) / 'case.json'
    for damage in ('running', 'missing_completion', 'missing_check', 'numeric_failure', 'false_green',
                   'wrong_setup', 'wrong_grid', 'source_archive', 'runtime', 'native_link', 'matrix_link',
                   'dataset', 'operator_drift', 'missing_mode', 'unresolved_mode', 'sensitivity',
                   'unstable_reference', 'different_spectrum', 'scientific_false_green', 'derivative', 'derivative_scales', 'taylor', 'solver_tolerance', 'selected_branch_missing', 'fine_state_gate', 'shifted_geometry', 'prefix', 'parent_link', 'probe_link', 'retained_count', 'fitted_weights', 'probe_sample', 'probe_primal', 'changed_program', 'changed_response_map', 'probe_physics'):
        modified = copy.deepcopy(original)
        change(modified, damage)
        path.write_text(json.dumps(modified))
        assert not verify_aligned_equilibrium_closure(results_root, path, certificate.resolve())['valid'], damage
        rejected.append(damage)
command = ['pytest.main', '-q', 'test/ad_triage_test.py', 'test/geometry_reference_scope_test.py']
import contextlib
import io
import pytest
stream = io.StringIO()
with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
    exit_code = int(pytest.main(['-q', 'test/ad_triage_test.py', 'test/geometry_reference_scope_test.py']))
log = root / 'closure-equilibrium-aligned-deep-verification-pytest.txt'
log.write_text(stream.getvalue())
assert exit_code == 0, stream.getvalue()
report = dict(status='passed', producer=reference(Path(__file__)), case=reference(case), certificate=reference(certificate),
              verification=verification, rejected_damaged_copies=rejected,
              original_failed_checks=[check for check in original['checks'] if not check['passed']],
              pytest_command=command, pytest_exit_code=exit_code, pytest_output=reference(log),
              audit_source=reference(Path('benchmarks/ad_demos/triage.py')),
              test_source=reference(Path('test/ad_triage_test.py')),
              provenance=collect(original['config'], source_directory=root/'closure-equilibrium-aligned-deep-verification-sources'),
              new_ocean_operator_calls=0, seconds=time.perf_counter()-started)
output.write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(dict(status=report['status'], seconds=report['seconds'], rejected=len(rejected),
                      failed_checks=report['original_failed_checks'], pytest=stream.getvalue().strip())))
