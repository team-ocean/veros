"""Only the missing near-exhausted native finite-bank endpoint."""
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

os.environ['JAX_PLATFORMS'] = 'cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import numpy as np
from native_finite_energy_policy_v1 import install, simulation

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / 'native-finite-energy-corner-v1-specification.json'
SPEC = json.loads(SPEC_PATH.read_text())
OUT = ROOT / 'native-finite-energy-corner-v1-cpu'
OUT.mkdir(exist_ok=False)
START = time.perf_counter()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


report = dict(status='running', producer=ref(__file__), specification=ref(SPEC_PATH),
              policy=ref(ROOT / 'native_finite_energy_policy_v1.py'), AD_calls=0,
              native_steps_requested=1, maximum_column_TS_pairs=200)
try:
    assert ref(SPEC['parent']['path']) == SPEC['parent']
    install(transport_diffusivity=1e6)
    model = simulation(prandtl=1., shear_amplitude=.4, unequal_banks=True, energy_multiplier=1e-12)
    prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
    initial = prepared.pack(model.state)
    final, _ = prepared.step(initial)
    prepared.check_status(final)
    report['settings'] = dict(model.state.settings.items())
    for label, carry in [('initial', initial), ('endpoint', final)]:
        path = OUT / (label + '.npz')
        np.savez_compressed(path, **{k: np.asarray(v) for k, v in carry.variables.items()})
        report[label] = ref(path)
    vs = final.variables
    nominal = np.asarray(vs.kappaM / vs.Prandtlnumber)[2:-2, 2:-2, :-1]
    ratio = np.ones_like(nominal)
    np.divide(np.asarray(vs.kappaH)[2:-2, 2:-2, :-1], nominal, out=ratio, where=nominal != 0)
    banks = np.asarray(vs.tke)[2:-2, 2:-2, :, int(vs.tau)]
    report.update(native_steps_completed=1, minimum_TKE=float(np.min(banks)), accepted_factors=ratio.mean(-1).tolist())
    assert np.isfinite(banks).all() and np.isfinite(ratio).all() and np.min(banks) >= 0
    report.update(status='measured', decision='Missing near-exhausted physical endpoint is archived. Independently reconstruct it and the earlier exact-zero endpoint. No product at exhaustion or broader adoption is claimed.')
except Exception as error:
    report.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
finally:
    report['seconds'] = time.perf_counter() - START
    (OUT / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k: report.get(k) for k in ('status','seconds','minimum_TKE')}), flush=True)
