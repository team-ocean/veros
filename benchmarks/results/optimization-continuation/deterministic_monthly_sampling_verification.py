"""Reconstruct monthly drift diagnostics and bind the deterministic execution evidence."""
from pathlib import Path
import hashlib
import json
import time

import numpy as np
root=Path(__file__).resolve().parent
path=root/'global-seasonal-monthly-deterministic-gpu/result.json'
output=root/'deterministic-monthly-sampling-verification.json'
assert not output.exists()
report=json.loads(path.read_text())
assert report['status']=='measured' and report['phase']=='complete'
assert not report['completed_case'] and not report['invariant_distribution_validated']
assert report['instrumentation_endpoint_bitwise_equal'] and report['instrumentation_endpoint_maximum_error']==0
assert report['config']['xla_flags'].strip()=='--xla_gpu_deterministic_ops=true'
assert report['config']['execution_variant']=='deterministic'
started=time.perf_counter()
for ref in (report['producer'],*report['parents'],report['deterministic_uninstrumented_map']):
    assert hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()==ref['sha256']
assert [row['year'] for row in report['years']]==list(range(21,51))
assert report['new_ocean_steps']==10800
for row in report['years']:
    assert np.isfinite(row['full_state_residual'])
    if 'packed_state' in row:
        ref=row['packed_state'];assert hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()==ref['sha256']
        with np.load(ref['path']) as data:assert data['state'].shape==(2332800,) and np.isfinite(data['state']).all()
monthly=np.asarray([row['monthly_observations'] for row in report['years']])
assert monthly.shape==(30,12,64) and np.isfinite(monthly).all()
rows=[]
for name,index in report['observable_indices'].items():
    series=monthly[:,:,index]
    annual=series.mean(axis=1)
    early,late=annual[:15],annual[15:]
    # The declared block screen uses seven nonoverlapping groups per half.
    errors=[np.std([block.mean() for block in np.array_split(half,7)],ddof=1)/np.sqrt(7) for half in (early,late)]
    drift=float(late.mean()-early.mean())
    error=float(np.hypot(*errors))
    stored=report['observables'][name]
    assert np.array_equal(series,stored['monthly']) and np.array_equal(annual,stored['annual'])
    assert np.isclose(drift,stored['split_drift'],rtol=1e-13,atol=1e-13)
    assert np.isclose(error,stored['split_block_standard_error'],rtol=1e-13,atol=1e-13)
    passed=abs(drift)<=3*error
    assert passed==stored['drift_screen_passed'] and not passed
    rows.append(dict(observable=name,first_half_mean=float(early.mean()),second_half_mean=float(late.mean()),split_drift=drift,split_block_standard_error=error,drift_in_block_standard_errors=abs(drift)/error,drift_screen_passed=False))
assert not report['drift_screen_passed']
output.write_text(json.dumps(dict(status='passed',producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),parent=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()),years=30,monthly_samples=360,observations=rows,strict_instrumentation_parity_verified=True,drift_screens_passed=False,new_ocean_steps=0,seconds=time.perf_counter()-started,completed_case=False,scope='Independent reconstruction of all three finite-window drift screens from the saved monthly vectors, with endpoint and source evidence bound. Block-error ratios are descriptive and conditional on the sampling assumptions; failure supports no stationary-sampling claim for this window. It does not prove absence of a later invariant distribution, physical chaos or invalidity of every statistical method.'),indent=2)+'\n')
print('Verified 360 monthly vectors; all three drift screens remain failed')
