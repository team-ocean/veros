"""Recover completed native trajectories without executing the numerical model."""
import json
from pathlib import Path
import time
import numpy as np
from native_finite_energy_temporal_saved_v1 import ref, checked, auditor, accounting, allocation, gates

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / 'native-finite-energy-temporal-recovery-v3-specification.json'
SPEC = json.loads(SPEC_PATH.read_text())
STARTED = time.perf_counter()
OUTPUT = ROOT / 'native-finite-energy-temporal-recovery-v3.json'
assert not OUTPUT.exists()


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def close(first, second):
    if isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            close(first[key], second[key])
    elif isinstance(first, list):
        assert len(first) == len(second)
        for x, y in zip(first, second):
            close(x, y)
    elif isinstance(first, (int, float)) and not isinstance(first, bool):
        np.testing.assert_allclose(first, second, rtol=1e-12, atol=1e-10)
    else:
        assert first == second


parent = json.loads(checked(SPEC['parent']).read_text())
guard = json.loads(checked(SPEC['failed_guard']).read_text())
assert guard['status'] == 'error' and guard['returncode'] == 1 and guard['stop_reason'] is None
log = checked(SPEC['failed_log']).read_text()
assert 'not JSON serializable' in log and 'bool' in log
assert parent['status'] == 'running' and parent['native_steps_completed'] == 1728
assert parent['native_steps_requested'] == 1728 and parent['maximum_new_column_TS_pairs'] == 345600
campaign = json.loads(checked(parent['specification']).read_text())
checked(parent['producer'])
checked(campaign['policy'])
checked(campaign['saved_accounting'])
pilot = json.loads(checked(campaign['pilot']).read_text())
assert json.loads(checked(campaign['pilot_verification']).read_text())['status'] == 'verified'
primal = json.loads(checked(campaign['primal']).read_text())
old = next(row for row in primal['runs'] if row['label'] == 'limited-1')
for name, digest in pilot['provenance']['source_sha256'].items():
    if name.startswith('veros/'):
        assert ref(ROOT.parents[2] / name)['sha256'] == digest, name

levels = []
pairs = 0
for level, count in zip(parent['levels'], (256, 512, 1024)):
    assert level['steps'] == count and level['dt_seconds'] == 3600 / count
    settings = level['settings']
    for name, value in settings.items():
        if name not in ('dt_mom', 'dt_tracer', 'runlen'):
            assert value == pilot['settings'][name]
    for name in ('runtime', 'versions', 'native_extensions', 'cpu_affinity'):
        assert level['provenance'][name] == pilot['provenance'][name]
    schema = level['carry_schema']
    assert schema == pilot['carry_schema']
    expected = set(schema['variables']) | {'carry_' + name for name in schema['carry_flags']}
    expected |= {'diagnostic_' + diagnostic + '_' + name
                 for diagnostic, fields in schema['diagnostics'].items() for name in fields}
    assert len(expected) == 145 and len(schema['variables']) == 98
    with np.load(checked(level['initial'])) as initial, np.load(checked(old['initial'])) as original:
        assert all(np.array_equal(initial[name], original[name]) for name in schema['variables'])
    rows = [json.loads(line) for line in checked(level['journal']).read_text().splitlines()]
    assert len(rows) == count
    scope = auditor(campaign['physical_verification'], settings)
    previous = level['initial']
    maximum_energy_ratio = 0.
    maximum_bank_residual = 0.
    for index, row in enumerate(rows):
        assert row['step'] == index + 1 and row['time_seconds'] == (index + 1) * 3600 / count
        if index == 0 and count == 256:
            with np.load(checked(previous)) as a, np.load(checked(row['initial'])) as b:
                assert set(a.files) == set(b.files) == expected
                assert all(np.array_equal(a[name], b[name]) for name in expected)
        else:
            assert row['initial'] == previous
        with np.load(checked(row['endpoint'])) as endpoint:
            assert set(endpoint.files) == expected
            assert all(np.isfinite(endpoint[name]).all() for name in expected)
            assert int(endpoint['carry_failure_code']) == 0 and int(endpoint['carry_failed_iteration']) == -1
            assert int(endpoint['itt']) == index + 1 and float(endpoint['time']) == row['time_seconds']
            tau = int(endpoint['tau'])
            assert all(np.all(endpoint[name][..., tau] == 0) for name in ('u', 'v', 'w'))
        _, physical = scope['audit'](row['initial'], row['endpoint'], row['physical']['label'], strict=False)
        close(physical, row['physical'])
        close(accounting(row['initial'], row['endpoint'], settings, scope), row['accounting'])
        maximum_energy_ratio = max(maximum_energy_ratio, abs(physical['energy_residual_J']) / physical['recovery_bound_J'])
        maximum_bank_residual = max(maximum_bank_residual, physical['relative_W_bank_equation_error'])
        pairs += 1
        previous = row['endpoint']
    assert previous == level['final']
    reconstructed = allocation(level['initial'], previous, rows, settings, scope)
    close(reconstructed, level['allocation'])
    levels.append(dict(steps=count, allocation=reconstructed, all_payloads_and_physical_pairs_verified=True,
                       maximum_energy_residual_to_bound=maximum_energy_ratio,
                       maximum_relative_W_bank_residual=maximum_bank_residual,
                       journal=level['journal'], initial=level['initial'], final=level['final']))
    print(json.dumps(dict(verified_level=count, physical_pairs_checked=pairs)), flush=True)

assert pairs == 1792
scope = auditor(campaign['physical_verification'], old['settings'])
_, physical = scope['audit'](old['initial'], old['endpoint'], 'preserved-hourly', strict=False)
hourly = allocation(old['initial'], old['endpoint'], [dict(physical=physical,
    accounting=accounting(old['initial'], old['endpoint'], old['settings'], scope))], old['settings'], scope)
decision = gates([level['allocation'] for level in levels], hourly)
result = dict(status='verified', producer=ref(__file__), specification=ref(SPEC_PATH),
    parent=SPEC['parent'], failed_guard=SPEC['failed_guard'], failed_log=SPEC['failed_log'],
    serialization_failure_preserved=True, schema=dict(variables=98, diagnostic_arrays=45, flags=2, total_arrays=145),
    physical_pairs_checked=pairs, newly_executed_model_steps=0, AD_calls=0, levels=levels,
    preserved_hourly_allocation=hourly, temporal_gates=decision, seconds=time.perf_counter()-STARTED,
    decision='Completed trajectories and full payload/physical equations are reconstructed from immutable journals. '
             'The original serialization failure and hourly control remain preserved. Read the unchanged temporal '
             'gate result and its scope; no global adoption, extra timestep, or boundary derivative follows.')
OUTPUT.write_text(json.dumps(result, indent=2, default=json_scalar) + '\n')
print(json.dumps(dict(status=result['status'], seconds=result['seconds'], temporal_gates=decision), default=json_scalar), flush=True)
