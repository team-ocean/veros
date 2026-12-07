"""Exact baseline replay to the missing annual pre-day172 ice-crossing state."""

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
import zipfile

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
SPEC_PATH = ROOT / 'annual-ice-crossing-baseline-v1-specification.json'
SPEC = json.loads(SPEC_PATH.read_text())
OUT = ROOT / 'annual-ice-crossing-baseline-v1-cpu'
OUT.mkdir(exist_ok=False)
STARTED = time.perf_counter()
report = dict(status='running', stage='source_admission', producer=None, specification=None,
              native_calls_requested=0, native_calls_completed=0, AD_calls=0, checkpoints=[],
              saved_bytes=0, timing=dict(setup_seconds=0., native_seconds=0., projection_seconds=0.,
              validation_seconds=0., IO_seconds=0.), checks=[])
model = None


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])['sha256'] == item['sha256'], item['path']
    return Path(item['path'])


def scalar(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(type(value).__name__)


def save():
    report['seconds'] = time.perf_counter() - STARTED
    temporary = OUT / 'progress.json.tmp'
    temporary.write_text(json.dumps(report, indent=2, default=scalar) + '\n')
    temporary.replace(OUT / 'result.json')


def check(condition, name):
    assert bool(condition), name


def arrays(label, values):
    started = time.perf_counter()
    path = OUT / (label + '.npz')
    assert not path.exists()
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, value in values.items():
            with archive.open(name + '.npy', 'w', force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)
    report['saved_bytes'] += path.stat().st_size
    assert report['saved_bytes'] <= SPEC['budget']['maximum_saved_bytes']
    report['timing']['IO_seconds'] += time.perf_counter() - started
    return ref(path)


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


def full_schema(state):
    return dict(variables=list(state.variables.fields()),
        diagnostics={name: list(item.variables.fields()) for name, item in state.diagnostics.items()
                     if name != 'snapshot' and getattr(item, 'variables', None) is not None},
        flags=['failure_code', 'failed_iteration'])


def pure_saved_functions():
    """Reuse previously verified pure inventory/predicate arithmetic only."""
    verified = json.loads(checked(SPEC['preflight_verification']).read_text())
    assert verified['status'] == 'verified'
    path = checked(verified['producer'])
    names = {'inventory', 'predicates'}
    nodes = [copy.deepcopy(node) for node in ast.parse(path.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    scope = dict(np=np, LD=LD, check=check)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), 'exec'), scope)
    return scope


save()
try:
    report.update(producer=ref(__file__), specification=ref(SPEC_PATH), helper=SPEC['helper'])
    checked(SPEC['helper'])
    predecessor_audit = json.loads(checked(SPEC['predecessor_verification']).read_text())
    check(predecessor_audit['status'] == 'verified', 'verified preceding baseline prefix')
    predecessor = json.loads(checked(SPEC['predecessor']).read_text())
    check(predecessor['status'] == 'measured' and predecessor['native_calls_completed'] == 120, 'complete preceding prefix')
    check(predecessor_audit['parent'] == SPEC['predecessor'], 'preceding report audit lineage')
    checkpoint = next(c for c in predecessor['checkpoints'] if c['step']==150)
    check(checkpoint['step'] == 150 and checkpoint['arrays'] == SPEC['resume_checkpoint'], 'exact verified day150 checkpoint')
    check(checkpoint['schema'] == predecessor['schema'] and checkpoint['parameters'] == predecessor['parameters'], 'preceding restart schema/parameters')
    original = json.loads(checked(SPEC['annual_parent']).read_text())
    local = json.loads(checked(SPEC['localization']).read_text())
    recovery = json.loads(checked(SPEC['GPU_operator_verification']).read_text())
    check(recovery['status'] == 'verified_saved_operator' and recovery['complete_original_GPU_operator'] == SPEC['GPU_operator'], 'exact GPU operator prerequisite')
    for name, digest in original['provenance']['source_sha256'].items():
        if name.startswith('veros/'):
            check(ref(REPO / name)['sha256'] == digest, name)
    versions = {name: metadata.version(name) for name in ('jax', 'jaxlib', 'numpy', 'scipy')}
    check(all(value == original['provenance']['versions'][name] for name, value in versions.items()), 'original installed numerical versions')
    frame = next(row for row in local['snapshots'] if row['input_step'] == 1)
    check(frame == SPEC['original_day_one_frame'], 'exact original day-one input reference')
    settings, config = original['settings'], original['config']
    from veros import runtime_settings
    runtime_settings.update(backend='numpy', device='cpu', float_type='float64', linear_solver='scipy',
                            diskless_mode=True, mpi_comm=None)
    check(np.finfo(LD).eps < np.finfo(float).eps, 'wider long-double arithmetic')
    started = time.perf_counter()
    solvers = ReferenceSolvers(checked(SPEC['GPU_operator']))
    source = install_extended_solvers(solvers)
    source_path = OUT / 'reference_island_kernel.py'
    source_path.write_text(source + '\n')
    report['island_variant'] = ref(source_path)
    model, observation, source = restore_model(checked(frame['arrays']), 'baseline', frame, settings, config, solvers, LD)
    source_path = OUT / 'ordinary_callbacks.py'
    source_path.write_text(source + '\n')
    report['callback_variant'] = ref(source_path)
    state = model.state
    check(ref(source_path)['sha256'] == predecessor['callback_variant']['sha256'], 'same preceding forcing/observation callback source')
    check(report['island_variant']['sha256'] == predecessor['island_variant']['sha256'], 'same preceding island solver source')
    check(SPEC['helper'] == predecessor['helper'] and SPEC['GPU_operator'] == predecessor['source_runtime']['operator'], 'unchanged helper/exact GPU operator')
    check(full_schema(state) == predecessor['schema'], 'same template full carry schema')
    with np.load(checked(SPEC['resume_checkpoint']), allow_pickle=False) as saved:
        check(set(saved.files) == set(payload(state)), 'complete checkpoint restoration schema')
        with state.variables.unlock():
            for name in state.variables.fields():
                state.variables.update({name: saved[name].copy()})
        for diagnostic, fields in predecessor['schema']['diagnostics'].items():
            item = state.diagnostics[diagnostic]
            with item.variables.unlock():
                item.variables.update({name: saved['diagnostic_' + diagnostic + '_' + name].copy() for name in fields})
        for name in predecessor['schema']['flags']:
            setattr(state, '_reference_' + name, saved['carry_' + name].copy())
        for name, value in payload(state).items():
            check(np.asarray(value).dtype == saved[name].dtype and np.array_equal(value, saved[name]), 'exact resumed full carry ' + name)
    check(float(state.variables.time) == checkpoint['absolute_time'] and int(state.variables.itt) == checkpoint['iteration'], 'exact resume clock')
    check(state._solver_residual_ok and int(state._reference_failure_code) == 0 and int(state._reference_failed_iteration) == -1, 'positive resume status')
    report['restored_predecessor'] = dict(report=SPEC['predecessor'], verification=SPEC['predecessor_verification'],
        checkpoint=SPEC['resume_checkpoint'], full_schema=predecessor['schema'], all_carry_arrays_equal=True)
    report['timing']['setup_seconds'] = time.perf_counter() - started
    scope = pure_saved_functions()
    report['initial'] = arrays('initial-full-carry', payload(state))
    report['schema'] = full_schema(state)
    parameters = {name: np.asarray(getattr(state.settings, name)) for name in state.settings._parameter_names}
    with np.load(checked(predecessor['parameters']), allow_pickle=False) as saved_parameters:
        check(set(parameters) == set(saved_parameters.files), 'unchanged parameter schema')
        for name, value in parameters.items():
            check(value.dtype == saved_parameters[name].dtype and np.array_equal(value, saved_parameters[name]), 'unchanged fixed parameter ' + name)
    report['parameters'] = predecessor['parameters']
    report['source_runtime'] = dict(versions=versions, backend=runtime_settings.backend, device=runtime_settings.device,
        float_type=runtime_settings.float_type, mpi_comm=None, num_proc=list(runtime_settings.num_proc),
        helper=SPEC['helper'], operator=SPEC['GPU_operator'], original_settings=settings,
        longdouble_mantissa_bits=np.finfo(LD).nmant, longdouble_itemsize=np.dtype(LD).itemsize,
        source_sha256={name: ref(REPO / name)['sha256'] for name in original['provenance']['source_sha256'] if name.startswith('veros/')})
    initial_time, initial_iteration = float(state.variables.time), int(state.variables.itt)
    check(initial_time == checkpoint['absolute_time'] and initial_iteration == checkpoint['iteration'], 'preserved resumed clock')
    check(report['source_runtime'] == predecessor['source_runtime'], 'exact preceding source/runtime configuration')
    with np.load(checked(SPEC['resume_checkpoint']), allow_pickle=False) as saved:
        for name, value in payload(state).items():
            check(np.asarray(value).dtype == saved[name].dtype and np.array_equal(value, saved[name]), 'lossless resumed carry ' + name)
    archived={row['step']:row for row in (json.loads(line) for line in checked(predecessor['journal']).read_text().splitlines())}
    def thermal_frame(values):
        names=('tau','taum1','taup1','time','itt','temp','salt','dtemp','dsalt','area_t','dzt','maskT','forc_temp_surface','forc_salt_surface','research_heat_mean','research_heat_seasonal','research_salt_mean','research_salt_seasonal')
        frame={n:values[n] for n in names}
        for name in ('sst_clim','qnec','qnet','dtemp_vmix','dtemp_hmix','dtemp_iso','dsalt_vmix','dsalt_hmix','dsalt_iso','u','v','w','kappaH','K_iso','Nsqr'):
            frame['point_'+name]=values[name][14,6].copy()
        return frame
    def compare_archived(step,branch):
        with np.load(checked(archived[step]['branch_observations']),allow_pickle=False) as prior:
            result={}
            for name,value in branch.items():
                reference=np.unpackbits(prior[name],count=value.size).reshape(value.shape).astype(bool)
                selected=state.variables.maskW.copy() if name=='convection' else state.variables.maskT[...,-1].copy()
                selected[:2]=selected[-2:]=False;selected[:,:2]=selected[:,-2:]=False
                if name=='convection':selected[...,-1]=False
                result[name]=int(np.count_nonzero((value!=reference)&selected))
        check(not any(result.values()),'exact archived baseline predicates')
        return result
    report['stage'] = 'baseline_ice_crossing_replay'
    journal_path = OUT / 'steps.jsonl'
    with journal_path.open('x') as journal:
        for index in range(21):
            step = index + 151
            report['native_calls_requested'] += 1
            check(report['native_calls_requested'] <= 21, 'fixed native call budget')
            before = {name: np.asarray(getattr(state.variables, name)).copy() for name in
                ('tau', 'taum1', 'taup1', 'time', 'itt', 'temp', 'salt', 'dtemp', 'dsalt', 'area_t', 'dzt', 'maskT')}
            branch = scope['predicates'](dict(state.variables.items()), settings)
            branch_comparison=compare_archived(step,branch)
            pre_frame=arrays(f'thermal-pre-{step:03d}',thermal_frame(dict(state.variables.items())))
            started = time.perf_counter()
            model.step(state)
            native_seconds = time.perf_counter() - started
            report['native_calls_completed'] += 1
            report['timing']['native_seconds'] += native_seconds
            started = time.perf_counter()
            values_now = payload(state)
            check(full_schema(state) == report['schema'], 'fixed complete carry schema')
            for name, value in values_now.items():
                value = np.asarray(value)
                check(np.isfinite(value).all(), 'finite ' + name)
                if value.dtype.kind == 'f':
                    check(value.dtype == np.dtype(LD), 'no floating downcast ' + name)
            check(state._solver_residual_ok and int(state._reference_failure_code) == 0
                  and int(state._reference_failed_iteration) == -1, 'native solver/status')
            for name, value in parameters.items():
                check(np.array_equal(np.asarray(getattr(state.settings, name)), value), 'fixed native parameter ' + name)
            check(float(state.variables.time) == initial_time + (index + 1) * settings['dt_tracer']
                  and int(state.variables.itt) == initial_iteration + index + 1, 'exact native clock')
            check((int(state.variables.taum1), int(state.variables.tau), int(state.variables.taup1))
                  == (int(before['tau']), int(before['taup1']), int(before['taum1'])), 'native time-index rotation')
            check(np.all(state.variables.salt[..., state.variables.tau][state.variables.maskT] > 0), 'positive wet salinity')
            physical = scope['inventory'](before, values_now, settings)
            for record in solvers.records:
                if record['kind'] == 'TDMA':
                    check(record['minimum_pivot'] > 0 and record['componentwise_backward_error'] <= 128 * np.finfo(LD).eps, 'full TDMA runtime monitor')
            report['timing']['validation_seconds'] += time.perf_counter() - started
            started = time.perf_counter()
            observations = np.asarray(observation.observe(SimpleNamespace(variables=state.variables)))
            check(observations.dtype == np.dtype(LD) and np.isfinite(observations).all(), 'extended observation arithmetic')
            with np.load(checked(archived[step]['branch_observations']),allow_pickle=False) as old:
                delta=observations-old['observations']
                check(np.array_equal(observations,old['observations']),'bitwise archived extended observations')
            report['timing']['projection_seconds'] += time.perf_counter() - started
            packed = {name: np.packbits(value.ravel()) for name, value in branch.items()}
            packed.update(observations=observations, convection_shape=np.asarray(branch['convection'].shape),
                          surface_shape=np.asarray(branch['ice'].shape))
            branch_ref = arrays(f'branches-observations-{step:03d}', packed)
            selected_samples = []
            if step in (151,171):
                for k, sample in enumerate(solvers.samples):
                    selected_samples.append(dict(kind=sample['kind'], arrays=arrays(f'linear-{step:03d}-{k:02d}',
                        {name: value for name, value in sample.items() if name != 'kind'})))
            row = dict(step=step, absolute_time=float(state.variables.time), iteration=int(state.variables.itt),
                native_seconds=native_seconds, original_observation_maximum_difference=float(np.max(abs(delta))),
                physical_inventory=physical, sampled_original_branch_comparison=branch_comparison, thermal_pre=pre_frame, thermal_post=arrays(f'thermal-post-{step:03d}',thermal_frame(values_now)),
                branch_observations=branch_ref, solver_monitors=solvers.records,
                selected_linear_samples=selected_samples, solver_timing_cumulative=solvers.timings.copy(),
                native_timers_cumulative={name: timer.total_time for name, timer in state.timers.items()})
            if step in (170,171):
                checkpoint = dict(step=step, arrays=arrays(f'checkpoint-{step:03d}', values_now),
                    parameters=report['parameters'], schema=report['schema'], source_runtime=report['source_runtime'],
                    absolute_time=float(state.variables.time), iteration=int(state.variables.itt))
                report['checkpoints'].append(checkpoint)
                row['checkpoint'] = checkpoint['arrays']
            journal.write(json.dumps(row, default=scalar) + '\n')
            journal.flush()
            check(journal.tell() <= SPEC['budget']['maximum_journal_bytes'], 'bounded append-only journal')
            # Bound retained arrays and monitor history to one native call.
            solvers.samples.clear()
            solvers.records.clear()
            check(not solvers.samples and not solvers.records, 'bounded solver recorder retention')
            del before, values_now, row
            if step % 3 == 0:
                save()
    final_branch=scope['predicates'](dict(state.variables.items()),settings)
    report['prestep172_branch_comparison']=compare_archived(172,final_branch)
    report['prestep172_thermal']=arrays('thermal-pre-172',thermal_frame(dict(state.variables.items())))
    report['prestep172_predicates']=arrays('predicates-pre-172',final_branch)
    check(report['native_calls_completed']==21 and len(report['checkpoints'])==2,'exact21day replay')
    report.update(status='measured',stage='baseline_pre172_complete',journal=ref(journal_path),final_checkpoint=report['checkpoints'][-1],
        average_native_step_seconds=report['timing']['native_seconds']/21,
        bitwise_archived_observations=True,
        decision='Only21unperturbed baseline days replayed from verified day150to preday172, with exact archived extended observations/predicates,172field fullcarry and thermal evidence. Rejected negative path not advanced. Independent local forcing/heat/margin and budget comparison required; original annualTaylor/branch failures unchanged.')

except Exception as error:
    report.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
    if model is not None:
        try:
            report['failed_current_carry'] = arrays('failed-current-carry', payload(model.state))
            if 'before' in locals():
                report['failed_prestep_budget_fields'] = arrays('failed-prestep-budget-fields', before)
            if 'branch' in locals():
                report['failed_prestep_predicates'] = arrays('failed-prestep-predicates', branch)
            report['failed_solver_monitors'] = solvers.records.copy()
            report['failed_linear_samples'] = [dict(kind=sample['kind'], arrays=arrays(f'failed-linear-{k:02d}',
                {name: value for name, value in sample.items() if name != 'kind'})) for k, sample in enumerate(solvers.samples)]
        except Exception as save_error:
            report['failed_carry_archive_error'] = str(save_error)
finally:
    save()
print(json.dumps({name: report.get(name) for name in ('status', 'stage', 'seconds', 'native_calls_completed', 'error')}, default=scalar), flush=True)
