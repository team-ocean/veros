"""Audit saved late TKE branches without new ocean operator evaluations."""

from pathlib import Path
import hashlib
import json
import time
import numpy as np

root = Path(__file__).parent
parent = Path('benchmarks/results/optimization-m1/derivative-path/long-native-gpu.json')
prior = json.loads(parent.read_text())
snapshots = {row['path']: row for row in prior['state_snapshots']}
path = root / 'late-tke-branch-audit.json'
assert not path.exists()
used, rows = {}, []
started = time.perf_counter()

def read(day, label):
    source = parent.parent / f'native-gpu-state-{day}-{label}.npz'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert snapshots[str(source)]['sha256'] == digest
    used[str(source)] = digest
    with np.load(source) as data:
        result = {key: data[key] for key in ('tau', 'tke', 'maskW')}
        if label == 'base':
            result['tangent_tke'] = data['tangent_tke']
    return result

for day in (1200, 2400, 3600):
    base = read(day, 'base')
    wet = base['maskW'][2:-2, 2:-2].astype(bool)
    b = base['tke'][2:-2, 2:-2, :, int(base['tau'])]
    tangent = base['tangent_tke'][2:-2, 2:-2, :, int(base['tau'])]
    active = wet & (tangent != 0)
    radii = abs(b[active] / tangent[active])
    radius_summary = dict(zip(('minimum', 'q01', 'q50'), np.quantile(radii, (0, .01, .5)).tolist()))
    for index, epsilon in enumerate((1e-5, 3e-6, 1e-6, 3e-7)):
        plus, minus = read(day, f'plus-{index}'), read(day, f'minus-{index}')
        p = plus['tke'][2:-2, 2:-2, :, int(plus['tau'])]
        m = minus['tke'][2:-2, 2:-2, :, int(minus['tau'])]
        flips = ((p > 0) != (m > 0)) & wet
        rows.append(dict(day=day, epsilon=epsilon, positivity_crossings=int(flips.sum()),
                         positive_base=int(((b>0) & wet).sum()), wet_points=int(wet.sum()),
                         first_order_crossing_radii=radius_summary,
                         tangent_prediction_crossings=int(((((b+epsilon*tangent)>0) != ((b-epsilon*tangent)>0)) & wet).sum()),
                         crossing_energy_max=float(np.max(np.maximum(abs(p), abs(m))[flips], initial=0))))
report = dict(status='measured', seconds=time.perf_counter()-started,
              producer=dict(path=__file__, sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
              parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
              snapshots=used, measurements=rows, new_ocean_operator_calls=0,
              scope='Signed TKE comparisons at three historical GPU checkpoints. First-order radii use the recorded accumulated tangent and are local predictions, not global differentiability radii. Observed branch crossings do not prove their contribution to the ten-year scalar discrepancy.')
path.write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(dict(seconds=report['seconds'], measurements=rows)))
