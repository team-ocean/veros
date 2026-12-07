"""Compare the saved original-scale wind pair with the native tangent at day 120."""
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / 'annual-extended-wind-day120-pair-1e6-v1-specification.json').read_text())
LD = np.longdouble
START = time.perf_counter()
report = dict(status='running', model_calls=0, AD_calls=0, GPU_calls=0)

def checked(item):
    path = Path(item['path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], str(path)
    return path

def triangular(matrix, rhs):
    result = np.zeros(rhs.shape, dtype=LD)
    for index in range(len(rhs)):
        result[index] = (rhs[index] - np.sum(matrix[index, :index] * result[:index], dtype=LD)) / matrix[index, index]
    return result

try:
    values, native_values = [], []
    for verification, parent, expected_control in zip(SPEC['verifications'], SPEC['parents'], (1e-6, -1e-6)):
        audit = json.loads(checked(verification).read_text())
        assert audit['status'] == 'verified' and audit['parent'] == parent
        result = json.loads(checked(parent).read_text())
        assert result['status'] == 'measured' and result['archived_wind_day120_observation_primal_passed']
        rows = [json.loads(line) for line in checked(result['journal']).read_text().splitlines()]
        last = rows[-1]
        assert last['step'] == 120
        with np.load(checked(last['branch_observations']), allow_pickle=False) as observation:
            assert observation['observations'].dtype == np.dtype(LD)
            values.append(observation['observations'].copy())
        source_spec = json.loads(checked(result['specification']).read_text())
        native_parent = json.loads(checked(source_spec['native_response_parent']).read_text())
        native_case = next(x for x in native_parent['evaluations'] if x['amplitude'] == expected_control)
        assert native_case['arrays'] == source_spec['native_perturbed_response']
        with np.load(checked(source_spec['native_perturbed_response']), allow_pickle=False) as native:
            native_values.append(native['values'][0].copy())
    with np.load(checked(SPEC['native_product']), allow_pickle=False) as native:
        tangent = native['tangent'][0, :60].astype(LD)
    with np.load(checked(SPEC['uncertainty']), allow_pickle=False) as source:
        cholesky = source['cholesky'][:60,:60].astype(LD)
    assert np.all(np.isfinite(cholesky)) and np.all(np.diag(cholesky) > 0)
    assert np.count_nonzero(np.triu(cholesky, 1)) == 0
    epsilon = LD('0.000001')
    centered = (values[0][:60] - values[1][:60]) / (2 * epsilon)
    old_centered = (native_values[0][:60].astype(LD) - native_values[1][:60].astype(LD)) / (2 * epsilon)
    native_whitened = triangular(cholesky, tangent)
    reference_whitened = triangular(cholesky, centered)
    old_whitened = triangular(cholesky, old_centered)
    for rhs, x in ((tangent, native_whitened), (centered, reference_whitened), (old_centered, old_whitened)):
        residual = cholesky @ x - rhs
        assert np.max(abs(residual)) <= 128*np.finfo(LD).eps*(np.max(abs(rhs))+np.max(abs(cholesky))*np.max(abs(x))*60+1)
    groups = []
    for group in range(4):
        sl = slice(group*15,(group+1)*15)
        norm = np.sqrt(np.sum(native_whitened[sl]**2,dtype=LD))
        error = np.sqrt(np.sum((reference_whitened[sl]-native_whitened[sl])**2,dtype=LD))
        old_error = np.sqrt(np.sum((old_whitened[sl]-native_whitened[sl])**2,dtype=LD))
        limit = LD('1e-8') + LD('0.002') * norm
        groups.append(dict(group=group, native_norm=float(norm), reference_error=float(error), native_ordinary_error=float(old_error), tolerance=float(limit), passed=bool(error<=limit)))
    report.update(status='measured', groups=groups, all_four_pass=all(x['passed'] for x in groups), epsilon=float(epsilon),
        decision='This is the first four groups at day120 for one original scale only. It cannot establish two adjacent scales, all twelve groups, an annual Taylor gate or fitting admission. Archived native failures remain unchanged; the extended forward and native tangent are different arithmetic implementations.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
report['seconds'] = time.perf_counter() - START
out = ROOT / 'annual-extended-wind-day120-pair-1e6-v1.json'
assert not out.exists()
out.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k:report.get(k) for k in ('status','all_four_pass','seconds','error')}),flush=True)
