"""Independent saved verification of the original -1e-6 wind prefix."""

import ast
import copy
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
SPEC_PATH = ROOT / 'annual-extended-wind-minus1-prefix-saved-v1-specification.json'
SPEC = json.loads(SPEC_PATH.read_text())
STARTED = time.perf_counter()
LD = np.longdouble
report = dict(status='running', checks=0, model_calls=0, AD_calls=0, GPU_calls=0,
              checkpoints=[], daily=[], linear_samples=[])


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])['sha256'] == item['sha256'], item['path']
    return Path(item['path'])


def check(value, name):
    report['checks'] += 1
    assert bool(value), name


def norm(value):
    return np.sqrt(np.sum(np.asarray(value, dtype=LD)**2, dtype=LD))


def decimal(value):
    return np.format_float_scientific(LD(value), precision=24, unique=False)


def selected_functions(verification):
    verified = json.loads(checked(verification).read_text())
    check(verified['status'] == 'verified', 'verified independent five-call prerequisite')
    path = checked(verified['producer'])
    names = {'projection', 'predicates'}
    functions = [copy.deepcopy(node) for node in ast.parse(path.read_text()).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    check(len(functions) == len(names), 'pure independent function declarations')
    scope = dict(np=np, LD=LD)
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[])), str(path), 'exec'), scope)
    return scope


try:
    parent = json.loads(checked(SPEC['parent']).read_text())
    primary_spec = json.loads(checked(parent['specification']).read_text())
    checked(parent['producer'])
    checked(primary_spec['helper'])
    preflight = json.loads(checked(primary_spec['preflight']).read_text())
    checked(parent['callback_variant'])
    checked(parent['island_variant'])
    check(parent['callback_variant']['sha256'] in {item['sha256'] for item in preflight['source_variants']
          if 'ordinary_callbacks_' in item['path']}, 'identical verified ordinary callback source')
    check(parent['island_variant']['sha256'] in {item['sha256'] for item in preflight['source_variants']
          if 'reference_island_kernel' in item['path']}, 'identical verified island solver variant')
    check(parent['status'] == 'measured' and parent['native_calls_requested'] == parent['native_calls_completed'] == 119
          and parent['AD_calls'] == 0, 'complete admitted prefix')
    original = json.loads(checked(primary_spec['annual_parent']).read_text())
    settings = original['settings']
    local = json.loads(checked(primary_spec['localization']).read_text())
    operator_recovery = json.loads(checked(primary_spec['GPU_operator_verification']).read_text())
    check(operator_recovery['status'] == 'verified_saved_operator'
          and operator_recovery['complete_original_GPU_operator'] == primary_spec['GPU_operator'], 'exact original GPU operator lineage')
    for name, expected in parent['source_runtime']['source_sha256'].items():
        check(ref(REPO / name)['sha256'] == expected == original['provenance']['source_sha256'][name], name)
    for name, version in parent['source_runtime']['versions'].items():
        check(version == original['provenance']['versions'][name], 'original version ' + name)
    check(np.dtype(parent['source_runtime']['float_type']) == np.dtype(LD)
          and parent['source_runtime']['backend'] == 'numpy' and parent['source_runtime']['device'] == 'cpu'
          and parent['source_runtime']['mpi_comm'] is None, 'explicit ordinary serial wider runtime')
    check(parent['source_runtime']['helper'] == primary_spec['helper']
          and parent['source_runtime']['operator'] == primary_spec['GPU_operator'], 'checkpoint runtime solver source')
    scope = selected_functions(primary_spec['preflight_verification'])
    rows = [json.loads(line) for line in checked(parent['journal']).read_text().splitlines()]
    check(len(rows) == 119, 'all streamed daily records')
    check([row['step'] for row in parent['checkpoints']] == [30, 60, 90, 120], 'four immutable checkpoints')
    schema = parent['schema']
    expected_names = set(schema['variables']) | {'carry_' + name for name in schema['flags']}
    expected_names |= {'diagnostic_' + name + '_' + field for name, fields in schema['diagnostics'].items() for field in fields}
    check(len(schema['variables']) == 125 and len(expected_names) == 172, 'full native/diagnostic/flag schema')
    initial_frame = next(row for row in local['snapshots'] if row['input_step'] == 1)
    check(initial_frame == primary_spec['original_day_one_frame'], 'original response day-one setup provenance')
    predecessor = json.loads(checked(primary_spec['firststep_report']).read_text())
    predecessor_verification = json.loads(checked(primary_spec['firststep_verification']).read_text())
    check(predecessor_verification['status'] == 'verified' and predecessor_verification['parent'] == primary_spec['firststep_report'], 'verified first-step reference')
    first = next(item for item in predecessor['cases'] if item['label'] == 'minus-1e-6')
    check(first['endpoint'] == primary_spec['resume_checkpoint'], 'verified first-step checkpoint reference')
    with np.load(checked(parent['initial']), allow_pickle=False) as initial, np.load(checked(primary_spec['resume_checkpoint']), allow_pickle=False) as old:
        check(set(initial.files) == expected_names == set(old.files), 'complete restored first-step carry')
        for name in expected_names:
            check(initial[name].dtype == old[name].dtype and np.array_equal(initial[name], old[name]), 'lossless restored ' + name)
        initial_time, initial_iteration = float(initial['time']), int(initial['itt'])
        initial_indices = tuple(int(initial[name]) for name in ('taum1', 'tau', 'taup1'))
    baseline_prefix = json.loads(checked(primary_spec['baseline_prefix']).read_text())
    with np.load(checked(parent['parameters']), allow_pickle=False) as actual, np.load(checked(baseline_prefix['parameters']), allow_pickle=False) as expected:
        check(set(actual.files) == set(expected.files), 'original fixed parameter schema')
        for name in actual.files:
            check(actual[name].dtype == expected[name].dtype and np.array_equal(actual[name], expected[name]), 'original fixed parameter ' + name)
    with np.load(checked(primary_spec['native_perturbed_response']), allow_pickle=False) as old:
        native_boundary = old['values'][0].copy()
        native_convection, native_ice = old['packed_convection_masks'][:120].copy(), old['packed_ice_masks'][:120].copy()
        native_parent = json.loads(checked(primary_spec['native_response_parent']).read_text())
        native_case = next(item for item in native_parent['evaluations'] if item['label'] == 'increment-minus-1e-06')
        check(native_case['amplitude'] == -1e-6 and native_case['arrays'] == primary_spec['native_perturbed_response'], 'original native wind control')
    with np.load(checked(parent['initial']), allow_pickle=False) as initial:
        wet = initial['maskW'].copy(); wet[:2] = wet[-2:] = False; wet[:, :2] = wet[:, -2:] = False; wet[..., -1] = False
        surface_wet = initial['maskT'][..., -1].copy(); surface_wet[:2] = surface_wet[-2:] = False; surface_wet[:, :2] = surface_wet[:, -2:] = False
    with np.load(checked(first['observations']), allow_pickle=False) as first_observation:
        c = np.unpackbits(native_convection[0], count=wet.size).reshape(wet.shape).astype(bool)
        i = np.unpackbits(native_ice[0], count=surface_wet.size).reshape(surface_wet.shape).astype(bool)
        differences = dict(convection=int(np.count_nonzero((first_observation['convection'] != c) & wet)), ice=int(np.count_nonzero((first_observation['ice'] != i) & surface_wet)))
        check(differences == parent['reused_day_one_branch_differences'], 'reused original day-one branch counts')
    checkpoints = {1: parent['initial']}
    checkpoints.update({row['step']: row['arrays'] for row in parent['checkpoints']})
    all_checkpoint_values = {}
    immutable_float_fields = ('dxt', 'dxu', 'dyt', 'dyu', 'zt', 'zw', 'dzt', 'dzw', 'cost', 'cosu', 'tantr',
        'ht', 'hu', 'hv', 'hur', 'hvr', 'area_t', 'area_u', 'area_v', 'psin', 'line_psin',
        'sss_clim', 'sst_clim', 'qnec', 'qnet', 'taux', 'tauy', 'research_wind_mean')
    for step, item in checkpoints.items():
        with np.load(checked(item), allow_pickle=False) as a, np.load(checked(parent['initial']), allow_pickle=False) as initial:
            check(set(a.files) == expected_names, 'checkpoint full schema')
            for name in expected_names:
                check(np.isfinite(a[name]).all(), 'checkpoint finite ' + name)
                if a[name].dtype.kind == 'f':
                    check(a[name].dtype == np.dtype(LD), 'checkpoint wider dtype ' + name)
                elif name not in ('itt', 'tau', 'taum1', 'taup1'):
                    check(np.array_equal(a[name], initial[name]), 'fixed integer/mask ' + name)
            for name in immutable_float_fields:
                check(np.array_equal(a[name], initial[name]), 'immutable geometry/forcing ' + name)
            check(float(a['time']) == initial_time + (step - 1) * settings['dt_tracer']
                  and int(a['itt']) == initial_iteration + (step - 1), 'checkpoint original phase/iteration')
            indices = initial_indices
            for _ in range((step - 1) % 3):
                indices = (indices[1], indices[2], indices[0])
            check(tuple(int(a[name]) for name in ('taum1', 'tau', 'taup1')) == indices, 'checkpoint time-index rotation')
            check(int(a['carry_failure_code']) == 0 and int(a['carry_failed_iteration']) == -1, 'checkpoint status')
            values = scope['projection'](a, settings)
            all_checkpoint_values[step] = values
            volume = a['area_t'][2:-2, 2:-2, None].astype(LD) * a['dzt'].astype(LD) * a['maskT'][2:-2, 2:-2]
            inventory = {}
            for name in ('temp', 'salt'):
                current = a[name][2:-2, 2:-2, :, int(a['tau'])].astype(LD)
                start = initial[name][2:-2, 2:-2, :, int(initial['tau'])].astype(LD)
                inventory[name] = dict(weighted_total_longdouble=decimal(np.sum(current * volume, dtype=LD)),
                    delta_from_initial_longdouble=decimal(np.sum((current - start) * volume, dtype=LD)))
            if step != 1:
                if step == 120:
                    check(np.allclose(values, native_boundary, rtol=1e-10, atol=1e-9), 'raw original wind day120 observation')
                checkpoint = next(row for row in parent['checkpoints'] if row['step'] == step)
                check(checkpoint['schema'] == schema and checkpoint['parameters'] == parent['parameters']
                      and checkpoint['source_runtime'] == parent['source_runtime'], 'full checkpoint restart provenance')
            report['checkpoints'].append(dict(step=step, arrays=item, physical_inventory=inventory,
                observation_maximum_difference=float(np.max(abs(values - native_boundary))) if step == 120 else None))
    native_total = 0.
    sample_refs = []
    monitor_counts = dict(TDMA=0, pressure=0, island=0)
    for index, row in enumerate(rows):
        step = index + 2
        check(row['step'] == step and row['iteration'] == initial_iteration + (step - 1)
              and row['absolute_time'] == initial_time + (step - 1) * settings['dt_tracer'], 'streamed chronology')
        native_total += row['native_seconds']
        for name, budget in row['physical_inventory'].items():
            check(np.isfinite(list(budget.values())).all() and abs(budget['residual']) <= budget['bound'], 'recorded daily budget inequality ' + name)
        for monitor in row['solver_monitors']:
            kind = monitor['kind']
            monitor_counts[kind] += 1
            if kind == 'TDMA':
                check(monitor['minimum_pivot'] > 0 and monitor['componentwise_backward_error'] <= 128 * np.finfo(LD).eps, 'recorded full TDMA monitor')
            if kind == 'pressure':
                check(monitor['wider'] and monitor['corrections'] <= 6
                      and monitor['componentwise_backward_error'] <= 128 * np.finfo(LD).eps, 'recorded full pressure monitor')
        with np.load(checked(row['branch_observations']), allow_pickle=False) as a:
            check(a['observations'].dtype == np.dtype(LD) and np.isfinite(a['observations']).all(), 'daily extended observation data')
            difference = float(np.max(abs(a['observations'] - native_boundary.astype(LD)))) if step == 120 else None
            if step == 120:
                check(np.allclose(a['observations'], native_boundary, rtol=1e-10, atol=1e-9), 'archived wind day120 observation criterion')
            check(difference == row['original_observation_maximum_difference'], 'recorded observation difference')
            for name, native, domain in (('convection', native_convection, wet), ('ice', native_ice, surface_wet)):
                actual = np.unpackbits(a[name], count=domain.size).reshape(domain.shape).astype(bool)
                target = np.unpackbits(native[step-1], count=domain.size).reshape(domain.shape).astype(bool)
                changes = int(np.count_nonzero((actual != target) & domain))
                check(changes == row['sampled_original_branch_comparison'][name], 'native perturbed branch count ' + name)
            if step in checkpoints and step:
                check(np.allclose(a['observations'], all_checkpoint_values[step], rtol=1e-12, atol=1e-11), 'raw checkpoint independent projection and stream')
            if step - 1 in checkpoints:
                with np.load(checked(checkpoints[step - 1]), allow_pickle=False) as before:
                    predicates = scope['predicates'](before, settings)
                    for name, mask in predicates.items():
                        packed = np.packbits(mask.ravel())
                        check(np.array_equal(packed, a[name]), 'raw checkpoint independently reconstructed next-step ' + name)
            report['daily'].append(dict(step=step, original_observation_maximum_difference=difference))
        if step in (2, 30, 60, 90, 120):
            sample_refs.extend((step, sample) for sample in row['selected_linear_samples'])
        else:
            check(not row['selected_linear_samples'], 'bounded selected linear sampling')
    check(monitor_counts == dict(TDMA=714, pressure=119, island=119), 'all full-system runtime monitor counts')
    check(native_total == parent['timing']['native_seconds'], 'native cost sums streamed timers')
    with np.load(checked(primary_spec['GPU_operator']), allow_pickle=False) as operator:
        coefficients = [operator['diagonal_' + str(k)].astype(LD) for k in range(len(operator['offsets']))]
        offsets = operator['offsets'].copy()
        shape = operator['boundary_mask'].shape
        def action(value, absolute=False):
            out = np.zeros(shape, dtype=LD)
            for coefficient, (di, dj) in zip(coefficients, offsets):
                for i in range(shape[0]):
                    if 0 <= i + di < shape[0]:
                        low, high = max(0, -int(dj)), min(shape[1], shape[1] - int(dj))
                        part = coefficient[i, low:high]
                        out[i, low:high] += (abs(part) if absolute else part) * value[i + di, low + dj:high + dj]
            return out
        counts = dict(TDMA=0, island=0, pressure=0)
        for step, item in sample_refs:
            with np.load(checked(item['arrays']), allow_pickle=False) as a:
                check(all(a[name].dtype == np.dtype(LD) and np.isfinite(a[name]).all() for name in a.files), 'selected wider finite linear arrays')
                counts[item['kind']] += 1
                x, rhs = a['solution'], a['rhs']
                if item['kind'] == 'pressure':
                    residual = action(x) - rhs
                    scale = action(abs(x), absolute=True) + abs(rhs)
                    check(np.max(abs(residual - a['residual']) / np.maximum(scale, np.finfo(LD).tiny)) <= 128 * np.finfo(LD).eps, 'pressure residual archive')
                    check(norm(residual) <= max(LD('1e-8'), 100 * np.finfo(float).eps * norm(rhs)), 'original physical pressure gate')
                    if step in checkpoints:
                        with np.load(checked(checkpoints[step]), allow_pickle=False) as b:
                            check(np.array_equal(x[2:-2, 2:-2], b['dpsi'][2:-2, 2:-2, int(b['tau'])]), 'selected pressure actual checkpoint solution')
                else:
                    matrix = a['matrix']
                    residual = np.sum(matrix * x[None, :], axis=1, dtype=LD) - rhs
                    scale = np.sum(abs(matrix) * abs(x)[None, :], axis=1, dtype=LD) + abs(rhs)
                error = np.max(abs(residual) / np.maximum(scale, np.finfo(LD).tiny))
                check(error <= 128 * np.finfo(LD).eps, 'independent selected ' + item['kind'] + ' backward error')
                report['linear_samples'].append(dict(step=step, kind=item['kind'], error=float(error), arrays=item['arrays']))
        check(counts == dict(TDMA=90, island=5, pressure=5), 'all immutable selected linear systems')
    guard = json.loads(checked(SPEC['parent_guard']).read_text())
    budget = primary_spec['budget']
    check(guard['resource_budget']['seconds'] <= budget['timeout_seconds']
          and guard['resource_budget']['sampled_peak_process_tree_mib'] <= budget['process_memory_mib'], 'measured guard cost and memory')
    actual_npz_bytes = sum(path.stat().st_size for path in Path(parent['initial']['path']).parent.glob('*.npz'))
    check(actual_npz_bytes == parent['saved_bytes'] <= budget['maximum_saved_bytes'], 'bounded saved NPZ cost')
    check(Path(parent['journal']['path']).stat().st_size <= budget['maximum_journal_bytes'], 'bounded streamed journal')
    check(parent['final_checkpoint'] == parent['checkpoints'][-1] and parent['archived_wind_day120_observation_primal_passed'], 'reusable final day120 checkpoint')
    report.update(status='verified', producer=ref(__file__), specification=ref(SPEC_PATH), parent=SPEC['parent'],
        cost=dict(guard_seconds=guard['resource_budget']['seconds'], peak_sampled_mib=guard['resource_budget']['sampled_peak_process_tree_mib'],
                  native_seconds=native_total, average_native_step_seconds=native_total/119, saved_npz_bytes=actual_npz_bytes),
        coverage=dict(raw='Restored first step and four complete checkpoints, 119 saved daily observation vectors, selected solver systems and raw checkpoint projections.',
            runtime_only='Daily tracer budget and solver monitors are source-audited records; missing raw daily states prevent independent full budget reconstruction.',
            branches='Saved daily convection and ice are compared on owned wet support against the original native perturbed path; raw checkpoints independently reconstruct subsequent predicates.',
            replay='Original native -1e-6 day120 observation tolerance only; no native full-state replay or full-year derivative claim.'),
        decision='Saved -1e-6 wind prefix verified within recorded scope. Branch differences are measured; no remaining wind path, full-year derivative or fitting is admitted.')
except Exception as error:
    report.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
report['seconds'] = time.perf_counter() - STARTED
path = ROOT / 'annual-extended-wind-minus1-prefix-saved-v1.json'
check(not path.exists(), 'unique new verification report')
path.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({name: report.get(name) for name in ('status', 'seconds', 'checks', 'error')}), flush=True)
