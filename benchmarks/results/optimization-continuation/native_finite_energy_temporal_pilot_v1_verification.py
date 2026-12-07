"""Independent prefix payload, chronology and unsheared energy reconstruction."""
import ast
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
LD = np.longdouble


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path']) == item
    return Path(item['path'])


path = ROOT / 'native-finite-energy-temporal-pilot-v1-cpu/result.json'
report = json.loads(path.read_text())
assert report['status'] == 'measured' and report['native_steps_completed'] == 64
spec = json.loads(checked(report['specification']).read_text())
checked(report['producer'])
checked(report['policy'])
constants = {}
source = REPO / 'veros/core/density/linear_eq.py'
assert ref(source)['sha256'] == report['provenance']['source_sha256']['veros/core/density/linear_eq.py']
for node in ast.parse(source.read_text()).body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        constants[node.targets[0].id] = eval(compile(ast.Expression(node.value), str(source), 'eval'), {}, constants)
s = report['settings']
assert not s['enable_partial_cells'] and s['eq_of_state_type'] == 1
dt, rho, g = map(LD, (s['dt_mom'], s['rho_0'], s['grav']))
bt, bs, eos_rho = (LD(constants[name]) for name in ('betaT', 'betaS', 'rho0'))
schema = report['carry_schema']
keys = set(schema['variables']) | {'carry_' + x for x in schema['carry_flags']}
for diagnostic, names in schema['diagnostics'].items():
    keys |= {'diagnostic_' + diagnostic + '_' + name for name in names}
rows = []
previous = report['initial']
for index, row in enumerate(report['steps'], 1):
    assert row['step'] == index and row['initial'] == previous
    with np.load(checked(previous)) as a, np.load(checked(row['endpoint'])) as b:
        assert set(a.files) == set(b.files) == keys
        assert all(np.isfinite(b[name]).all() for name in b.files)
        assert int(b['carry_failure_code']) == 0 and int(b['itt']) == index
        assert LD(b['time']) == index * dt and LD(b['time']) - LD(a['time']) == dt
        old, new = int(a['tau']), int(b['tau'])
        physical = np.s_[2:-2, 2:-2]
        h = a['dzt'].astype(LD)
        volume = a['area_t'][physical].astype(LD)[..., None] * h * a['maskT'][physical]
        width = a['dzw'].astype(LD).copy()
        width[-1] /= 2
        wvolume = a['area_t'][physical].astype(LD)[..., None] * width * a['maskW'][physical]
        before, after = a['tke'][physical][..., old].astype(LD), b['tke'][physical][..., new].astype(LD)
        assert np.min(after) >= 0
        for velocity in ('u', 'v', 'w'):
            assert np.all(b[velocity] == 0)
        T0, T1 = a['temp'][physical][..., old].astype(LD), b['temp'][physical][..., new].astype(LD)
        S0, S1 = a['salt'][physical][..., old].astype(LD), b['salt'][physical][..., new].astype(LD)
        buoyancy = g * eos_rho / rho * (bt * np.diff(T1, axis=-1) - bs * np.diff(S1, axis=-1)) / a['dzw'][:-1]
        work = np.zeros_like(after)
        work[..., :-1] = dt * b['kappaH'][physical][..., :-1] * buoyancy
        gamma = LD(s['c_eps']) * b['sqrttke'][physical].astype(LD) / b['mxl'][physical]
        bank_error = np.max(abs((1 + dt * gamma) * after - before + work) / np.maximum(before, LD('1e-300')))
        assert bank_error < 500 * np.finfo(float).eps
        pe = g * eos_rho * np.sum((-bt * (T1 - T0) + bs * (S1 - S0)) * volume * a['zt'])
        heat = rho * dt * np.sum(b['tke_diss'][physical].astype(LD) * wvolume)
        energy_change = rho * np.sum((after - before) * wvolume)
        bound = LD(row['physical']['recovery_bound_J'])
        assert heat >= 0 and abs(pe + energy_change + heat) <= bound
        assert abs(pe - rho * np.sum(work * wvolume)) <= bound
        inventories = [abs(np.sum(delta * volume)) / max(abs(np.sum(start * volume)), 1)
                       for delta, start in ((T1-T0, T0), (S1-S0, S0))]
        assert max(inventories) <= LD('1e-12')
        nominal = b['kappaM'] / b['Prandtlnumber']
        assert np.array_equal(b['kappaH'], nominal)
        rows.append(dict(step=index, minimum_TKE=float(after.min()), bank_relative_error=float(bank_error),
                         incremental_energy_residual_J=float(pe+energy_change+heat),
                         recovery_bound_J=float(bound), inventory_relative_errors=list(map(float, inventories))))
    previous = row['endpoint']
assert previous == report['final'] and report['final_native_time_seconds'] == 900
result = dict(status='verified', producer=ref(__file__), parent=ref(path), prefix_steps=64,
              payload_arrays_per_carry=len(keys), all_carry_fields_and_flags_verified=True,
              independent_physical_reconstruction=rows, model_steps=0, AD_calls=0,
              decision='The complete unsheared 64-step prefix verifies independently and may be reused under exact source/runtime compatibility. This is cost/prefix admission, not full-horizon temporal adequacy or physical adoption.')
output = ROOT / 'native-finite-energy-temporal-pilot-v1-verification.json'
assert not output.exists()
output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: result[k] for k in ('status','prefix_steps','payload_arrays_per_carry')}))
