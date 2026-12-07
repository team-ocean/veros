"""Compare archived extended-baseline paths with the native wind tangent baseline."""
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / 'annual-extended-wind-lineage-v1-specification.json').read_text())
START = time.perf_counter()
report = dict(status='running', model_calls=0, AD_calls=0, GPU_calls=0, comparisons=[])

def check_ref(item):
    path = Path(item['path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], str(path)
    return path

try:
    parents = [json.loads(check_ref(item).read_text()) for item in SPEC['baseline_verifications']]
    assert all(p['status'] == 'verified' and p['parent'] == parent for p, parent in zip(parents, SPEC['baseline_reports']))
    assert len(parents) == len(SPEC['baseline_reports']) == 3
    native_verified = json.loads(check_ref(SPEC['native_conditioning_verification']).read_text())
    assert native_verified['status'] == 'passed' and native_verified['all360_native_baseline_sign_masks_bitwise']
    native_path = check_ref(SPEC['native_daily_nsqr'])
    with np.load(native_path, allow_pickle=False) as native:
        wet = native['wet']
        assert wet.dtype == bool
        for item in SPEC['baseline_reports']:
            baseline = json.loads(check_ref(item).read_text())
            assert baseline['status'] == 'measured'
            rows = [json.loads(line) for line in check_ref(baseline['journal']).read_text().splitlines()]
            for row in rows:
                step = row['step']
                with np.load(check_ref(row['branch_observations']), allow_pickle=False) as value:
                    extended = np.unpackbits(value['convection'], count=wet.size).reshape(wet.shape).astype(bool)
                    native_mask = native[f'Nsqr-{step-1:03d}'] < 0
                    mismatches = np.argwhere((extended != native_mask) & wet)
                    report['comparisons'].append(dict(step=step, convection_changed_wet_count=len(mismatches),
                        first_index=mismatches[0].tolist() if len(mismatches) else None))
    assert [x['step'] for x in report['comparisons']] == list(range(1,361))
    report.update(status='measured', native_conditioning_verification=SPEC['native_conditioning_verification'],
        changed_wet_interface_days=sum(x['convection_changed_wet_count'] for x in report['comparisons']),
        changed_days=sum(x['convection_changed_wet_count'] > 0 for x in report['comparisons']),
        decision='This compares convection signs on recorded owned wet interfaces only. It does not establish ice or neutral branch identity, product equivalence, or a full-year perturbed response. Preserve any differences and inspect their relevance before a wind finite-difference campaign.')
except Exception as error:
    report.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
report['seconds'] = time.perf_counter() - START
out = ROOT / 'annual-extended-wind-lineage-v1.json'
assert not out.exists()
out.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({key: report.get(key) for key in ('status','changed_wet_interface_days','changed_days','seconds','error')}), flush=True)
