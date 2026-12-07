"""Preflight the original mean-wind controls in the extended ordinary reference."""
import ast
import copy
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time
import traceback

try:
    import mpi4py
except ImportError:
    pass
else:
    mpi4py.rc.initialize = False
os.environ.update(VEROS_BACKEND='numpy', VEROS_DEVICE='cpu', VEROS_FLOAT_TYPE='float64')
import numpy as np
from annual_extended_native_reference_v2 import ReferenceSolvers, restore_model, install_extended_solvers, LD

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
SPEC_PATH = ROOT / 'annual-extended-wind6-firststep-v1-specification.json'
SPEC = json.loads(SPEC_PATH.read_text())
OUT = ROOT / 'annual-extended-wind6-firststep-v1-cpu'
OUT.mkdir(exist_ok=False)
START = time.perf_counter()
report = dict(status='running', stage='admission', model_calls=0, AD_calls=0, cases=[], checks=[])

def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def checked(item):
    assert ref(item['path']) == item, item['path']
    return Path(item['path'])

def check(value, name):
    report['checks'].append(dict(name=name, passed=bool(value)))
    assert bool(value), name

def payload(state):
    result = dict(state.variables.items())
    for name, diagnostic in state.diagnostics.items():
        if name == 'snapshot' or getattr(diagnostic, 'variables', None) is None:
            continue
        for field, value in diagnostic.variables.items():
            result['diagnostic_' + name + '_' + field] = value
    result['carry_failure_code'] = state._reference_failure_code
    result['carry_failed_iteration'] = state._reference_failed_iteration
    return result

def arrays(label, values):
    path = OUT / (label + '.npz')
    assert not path.exists()
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in values.items()})
    assert sum(p.stat().st_size for p in OUT.glob('*.npz')) <= SPEC['budget']['maximum_saved_bytes']
    return ref(path)

def pure_functions():
    verification = json.loads(checked(SPEC['independent_preflight']).read_text())
    check(verification['status'] == 'verified', 'verified five-call reference')
    path = checked(verification['producer'])
    names = {'inventory', 'predicates'}
    nodes = [copy.deepcopy(n) for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    check(len(nodes) == len(names), 'pure independent functions')
    scope = dict(np=np, LD=LD, check=check)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), 'exec'), scope)
    return scope

try:
    for item in SPEC['baseline_verifications']:
        check(json.loads(checked(item).read_text())['status'] == 'verified', 'verified baseline segment')
    lineage = json.loads(checked(SPEC['convection_lineage']).read_text())
    check(lineage['status'] == 'measured' and lineage['changed_days'] == 0, 'saved convection lineage')
    original = json.loads(checked(SPEC['annual_parent']).read_text())
    local = json.loads(checked(SPEC['localization']).read_text())
    frame = next(item for item in local['snapshots'] if item['input_step'] == 1)
    check(frame == SPEC['original_day_one_frame'], 'original day-one frame')
    for name, digest in original['provenance']['source_sha256'].items():
        if name.startswith('veros/'):
            check(ref(REPO / name)['sha256'] == digest, 'original native source ' + name)
    check(checked(SPEC['research_ocean_source']) == REPO / 'benchmarks/ad_demos/research_ocean.py' and SPEC['research_ocean_source']['sha256'] == original['provenance']['source_sha256']['benchmarks/ad_demos/research_ocean.py'], 'original control and callback source')
    checked(SPEC['helper'])
    check(np.finfo(LD).nmant == 63, 'preflight reference precision')
    for name in ('jax', 'jaxlib', 'numpy', 'scipy'):
        check(metadata.version(name) == original['provenance']['versions'][name], 'original runtime version ' + name)
    from veros import runtime_settings
    runtime_settings.update(backend='numpy', device='cpu', float_type='float64', linear_solver='scipy', diskless_mode=True, mpi_comm=None)
    solvers = ReferenceSolvers(checked(SPEC['GPU_operator']))
    island_source = install_extended_solvers(solvers)
    scope = pure_functions()
    settings, config = original['settings'], original['config']
    check(config['setup'] == 'global_4deg' and settings['enable_cyclic_x'], 'original global cyclic setup')
    with np.load(checked(SPEC['original_daily_series']), allow_pickle=False) as archive:
        native_day_one = archive['baseline'][0].copy()
    parent_preflight = json.loads(checked(SPEC['preflight_result']).read_text())
    rows = []
    for label, amplitude in SPEC['controls']:
        report['stage'] = label
        model, observation, callback_source = restore_model(checked(frame['arrays']), 'baseline', frame, settings, config, solvers, LD)
        state = model.state
        check(hashlib.sha256((callback_source + '\n').encode()).hexdigest() in
              {x['sha256'] for x in parent_preflight['source_variants'] if 'ordinary_callbacks_' in x['path']}, 'verified callback source')
        check(hashlib.sha256((island_source + '\n').encode()).hexdigest() in
              {x['sha256'] for x in parent_preflight['source_variants'] if 'reference_island_kernel' in x['path']}, 'verified island source')
        vs = state.variables
        with np.load(checked(frame['arrays']), allow_pickle=False) as original_frame:
            for name, value in payload(state).items():
                check(np.array_equal(np.asarray(value).astype(original_frame['baseline_' + name].dtype), original_frame['baseline_' + name]), 'lossless original input ' + name)
        # The original control multiplies binary64 0.02, the scalar control and a
        # unit south-latitude wet-U mask, then applies cyclic halo boundaries.
        latitude = np.asarray(vs.yt[2:-2])
        south = np.broadcast_to((latitude[None, :] > -65) & (latitude[None, :] < -30), vs.maskU[2:-2, 2:-2, -1].shape)
        wind = south * np.asarray(vs.maskU[2:-2, 2:-2, -1])
        wind = wind / max(float(np.max(wind)), 1.)
        field = np.zeros(vs.research_wind_mean.shape, dtype=np.float64)
        field[2:-2, 2:-2] = np.float64(.02) * np.float64(amplitude) * wind
        field[-2:] = field[2:4]
        field[:2] = field[-4:-2]
        with vs.unlock():
            vs.update(research_wind_mean=field.astype(LD))
        before = {name: np.asarray(value).copy() for name, value in payload(state).items()}
        check(np.array_equal(before['research_wind_mean'], field.astype(LD)), 'exact original binary64 wind pattern')
        start_branches = scope['predicates'](before, settings)
        input_ref = arrays(label + '-input', before)
        report['model_calls'] += 1
        check(report['model_calls'] <= 2, 'two-call budget')
        model.step(state)
        after = payload(state)
        for name, value in after.items():
            value = np.asarray(value)
            check(np.isfinite(value).all(), 'finite endpoint ' + name)
            if value.dtype.kind == 'f':
                check(value.dtype == np.dtype(LD), 'wider endpoint ' + name)
        check(state._solver_residual_ok and int(state._reference_failure_code) == 0 and int(state._reference_failed_iteration) == -1, 'native solver status')
        check(np.all(vs.salt[..., vs.tau][vs.maskT] > 0), 'positive wet salinity')
        inventory = scope['inventory'](before, after, settings)
        observations = np.asarray(observation.observe(SimpleNamespace(variables=vs)))
        check(observations.dtype == np.dtype(LD) and np.isfinite(observations).all(), 'extended physical observations')
        if amplitude == 0.:
            check(np.allclose(observations, native_day_one, rtol=1e-10, atol=1e-9), 'original baseline day-one observation')
        end_ref = arrays(label + '-endpoint', after)
        observation_ref = arrays(label + '-observations', dict(values=observations, **start_branches))
        rows.append(dict(label=label, amplitude=amplitude, input=input_ref, endpoint=end_ref,
                         observations=observation_ref, physical_inventory=inventory, solver_monitors=solvers.records.copy()))
        report['cases'] = rows
        solvers.records.clear()
        solvers.samples.clear()
    baseline_audit = json.loads(checked(SPEC['baseline_firststep_verification']).read_text())
    baseline_report = json.loads(checked(SPEC['baseline_firststep_report']).read_text())
    check(baseline_audit['status'] == 'verified' and baseline_audit['parent'] == SPEC['baseline_firststep_report'], 'verified baseline first step')
    baseline = next(row for row in baseline_report['cases'] if row['label'] == 'baseline')
    with np.load(checked(baseline['endpoint']), allow_pickle=False) as old:
        stress0 = old['surface_taux'].copy()
    for row in rows:
        with np.load(row['input']['path'], allow_pickle=False) as initial, np.load(row['endpoint']['path'], allow_pickle=False) as end:
            expected = initial['research_wind_mean'] * initial['maskU'][..., -1]
            residual = (end['surface_taux'] - stress0) - expected
            bound = 128 * np.finfo(LD).eps * (np.max(abs(end['surface_taux'])) + np.max(abs(stress0)) + np.max(abs(expected)) + 1)
            check(np.max(abs(residual)) <= bound, 'actual native surface wind forcing ' + row['label'])
    report.update(status='measured', stage='complete', controls=SPEC['controls'], precision_bits=np.finfo(LD).nmant,
        decision='Two separately specified wider-control first steps only; no annual perturbed response, derivative acceptance, production support or fitting follows. Preserve full carry and physical monitors for independent verification.')
except Exception as error:
    report.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
report['seconds'] = time.perf_counter() - START
(OUT / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({key:report.get(key) for key in ('status','stage','model_calls','seconds','error')}), flush=True)
