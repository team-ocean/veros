"""Independently reconstruct saved first-step original wind-control evidence."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / 'annual-extended-wind6-firststep-saved-v1-specification.json'
SPEC = json.loads(SPEC_PATH.read_text())
LD = np.longdouble
START = time.perf_counter()
report = dict(status='running', checks=0, cases=[], model_calls=0, AD_calls=0, GPU_calls=0)

def checked(item):
    path = Path(item['path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], str(path)
    return path

def check(value, name):
    report['checks'] += 1
    assert bool(value), name

try:
    parent = json.loads(checked(SPEC['parent']).read_text())
    original_spec = json.loads(checked(SPEC['primary_spec']).read_text())
    check(parent['status'] == 'measured' and parent['model_calls'] == 2 and parent['AD_calls'] == 0, 'two completed native steps')
    check(parent['controls'] == original_spec['controls'], 'original configured controls')
    checked(original_spec['producer']); checked(original_spec['guard']); checked(original_spec['research_ocean_source'])
    original = json.loads(checked(original_spec['annual_parent']).read_text())
    preflight = json.loads(checked(original_spec['independent_preflight']).read_text())
    check(preflight['status'] == 'verified', 'verified reference prerequisite')
    src = checked(preflight['producer'])
    nodes = [copy.deepcopy(n) for n in ast.parse(src.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'projection']
    check(len(nodes) == 1, 'independent physical projection source')
    scope = dict(np=np, LD=LD)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(src), 'exec'), scope)
    settings = original['settings']
    frame = original_spec['original_day_one_frame']
    with np.load(checked(frame['arrays']), allow_pickle=False) as archive:
        source_names = {k[len('baseline_'):] for k in archive.files if k.startswith('baseline_') and not k.startswith('baseline_parameter_')}
        baseline_audit = json.loads(checked(original_spec['baseline_firststep_verification']).read_text())
        baseline_report = json.loads(checked(original_spec['baseline_firststep_report']).read_text())
        check(baseline_audit['status'] == 'verified' and baseline_audit['parent'] == original_spec['baseline_firststep_report'], 'verified baseline first step')
        baseline = next(row for row in baseline_report['cases'] if row['label'] == 'baseline')
        with np.load(checked(baseline['endpoint']), allow_pickle=False) as initial_endpoint:
            baseline_stress = initial_endpoint['surface_taux'].copy()
        for case, (expected_label, amplitude) in zip(parent['cases'], original_spec['controls']):
            check(case['label'] == expected_label and case['amplitude'] == amplitude, 'case control')
            with np.load(checked(case['input']), allow_pickle=False) as before, np.load(checked(case['endpoint']), allow_pickle=False) as after, np.load(checked(case['observations']), allow_pickle=False) as observations:
                check(set(before.files) == source_names == set(after.files), 'complete input and endpoint carry')
                for name in source_names:
                    x, y = before[name], after[name]
                    check(np.isfinite(x).all() and np.isfinite(y).all(), 'finite carry ' + name)
                    if x.dtype.kind == 'f':
                        check(x.dtype == np.dtype(LD) and y.dtype == np.dtype(LD), 'extended carry ' + name)
                    if name != 'research_wind_mean':
                        check(np.array_equal(x.astype(archive['baseline_' + name].dtype), archive['baseline_' + name]), 'original input ' + name)
                lat = before['yt'][2:-2]
                mask = before['maskU'][2:-2, 2:-2, -1]
                south = np.broadcast_to((lat[None, :] > -65) & (lat[None, :] < -30), mask.shape)
                pattern = (south * mask) / max(float(np.max(south * mask)), 1.)
                field = np.zeros(before['research_wind_mean'].shape, dtype=np.float64)
                field[2:-2, 2:-2] = np.float64(.02) * np.float64(amplitude) * pattern
                field[-2:] = field[2:4]; field[:2] = field[-4:-2]
                check(np.array_equal(before['research_wind_mean'], field.astype(LD)), 'original wind control and halos')
                expected = before['research_wind_mean'] * before['maskU'][..., -1]
                residual = (after['surface_taux'] - baseline_stress) - expected
                bound = 128 * np.finfo(LD).eps * (np.max(abs(after['surface_taux'])) + np.max(abs(baseline_stress)) + np.max(abs(expected)) + 1)
                check(np.max(abs(residual)) <= bound, 'actual surface wind forcing')
                values = scope['projection'](after, settings)
                check(np.allclose(values, observations['values'], rtol=1e-12, atol=1e-11), 'independent physical projection')
                volume = before['area_t'][2:-2,2:-2,None] * before['dzt'] * before['maskT'][2:-2,2:-2]
                tau, old, new = (int(before['tau']), int(before['taum1']), int(after['tau']))
                for name in ('temp', 'salt'):
                    x, y = before[name][2:-2,2:-2,:,tau], after[name][2:-2,2:-2,:,new]
                    change = np.sum((y-x)*volume, dtype=LD)
                    forcing = LD(settings['dt_tracer']) * np.sum(after['forc_'+name+'_surface'][2:-2,2:-2]*before['area_t'][2:-2,2:-2], dtype=LD)
                    current = np.sum(after['d'+name][2:-2,2:-2,:,tau]*volume, dtype=LD)
                    previous = np.sum(before['d'+name][2:-2,2:-2,:,old]*volume, dtype=LD)
                    advection = LD(settings['dt_tracer']) * ((LD(1.5)+LD(settings['AB_eps']))*current-(LD(.5)+LD(settings['AB_eps']))*previous)
                    tolerance = 500*np.finfo(LD).eps*(np.sum((abs(x)+abs(y))*volume,dtype=LD)+abs(forcing)+abs(advection)+1)
                    check(abs(change-forcing-advection)<=tolerance, 'independent tracer budget '+name)
                for monitor in case['solver_monitors']:
                    if monitor['kind'] == 'TDMA':
                        check(monitor['minimum_pivot'] > 0 and monitor['componentwise_backward_error'] <= 128*np.finfo(LD).eps, 'recorded TDMA monitor')
                    if monitor['kind'] == 'pressure':
                        check(monitor['wider'] and monitor['componentwise_backward_error'] <= 128*np.finfo(LD).eps, 'recorded pressure monitor')
                report['cases'].append(dict(label=case['label'], amplitude=amplitude, forcing_error=float(np.max(abs(residual))), projection_error=float(np.max(abs(values-observations['values'])))))
    guard = json.loads(checked(SPEC['parent_guard']).read_text())['resource_budget']
    check(guard['seconds'] <= original_spec['budget']['timeout_seconds'] and guard['sampled_peak_process_tree_mib'] <= original_spec['budget']['process_memory_mib'], 'producer guard')
    report.update(status='verified', parent=SPEC['parent'], primary_spec=SPEC['primary_spec'],
        decision='Two revised-scale first-step control/forcing/physical checks verified from raw saved arrays. Linear solver checks here are recorded runtime monitors; raw selected systems were not retained. This does not establish annual perturbation, tangent agreement or fitting admission.')
except Exception as error:
    report.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
report['seconds'] = time.perf_counter() - START
out = ROOT / 'annual-extended-wind6-firststep-saved-v1.json'
assert not out.exists()
out.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k:report.get(k) for k in ('status','checks','seconds','error')}), flush=True)
