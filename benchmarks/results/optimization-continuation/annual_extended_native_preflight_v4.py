"""Five ordinary native calls for extended-reference feasibility and cost."""

import ast
import hashlib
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
from annual_extended_native_reference_v2 import ReferenceSolvers, restore_model, install_extended_solvers, dense_solve, LD, norm

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
SPEC_PATH = ROOT / 'annual-extended-native-preflight-v4-specification.json'
SPEC = json.loads(SPEC_PATH.read_text())
OUT = ROOT / 'annual-extended-native-preflight-v4-cpu'
OUT.mkdir(exist_ok=False)
STARTED = time.perf_counter()
report = dict(status='running', model_calls=0, AD_calls=0, cases=[], checks=[], source_variants=[],
              timing={}, snapshot_bytes=0, production_sources_changed=False)


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])['sha256'] == item['sha256'], item['path']
    return Path(item['path'])


def scalar(value):
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(type(value).__name__)


def save():
    report['seconds'] = time.perf_counter() - STARTED
    path = OUT / 'result.json'
    temporary = OUT / 'progress.json.tmp'
    temporary.write_text(json.dumps(report, indent=2, default=scalar) + '\n')
    temporary.replace(path)


def check(name, condition, detail):
    report['checks'].append(dict(name=name, passed=bool(condition), detail=detail))
    save()
    assert condition, name


def arrays(label, values):
    path = OUT / (label + '.npz')
    assert not path.exists()
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, value in values.items():
            with archive.open(name + '.npy', 'w', force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)
    report['snapshot_bytes'] += path.stat().st_size
    assert report['snapshot_bytes'] <= SPEC['budget']['maximum_saved_bytes']
    return ref(path)


def payload(state):
    values = dict(state.variables.items())
    for name, item in state.diagnostics.items():
        if name == 'snapshot' or getattr(item, 'variables', None) is None:
            continue
        for field, value in item.variables.items():
            values['diagnostic_' + name + '_' + field] = value
    values['carry_failure_code'] = state._reference_failure_code
    values['carry_failed_iteration'] = state._reference_failed_iteration
    return values


def branches(state):
    vs, settings = state.variables, state.settings
    from veros.tools import get_periodic_interval
    (n1, f1), (n2, f2) = get_periodic_interval(vs.time, 360 * 86400., 360 * 86400. / 12., 12)
    sst = f1 * vs.sst_clim[:, :, n1] + f2 * vs.sst_clim[:, :, n2]
    qnec = f1 * vs.qnec[:, :, n1] + f2 * vs.qnec[:, :, n2]
    qnet = f1 * vs.qnet[:, :, n1] + f2 * vs.qnet[:, :, n2]
    raw = (qnet + qnec * (sst - vs.temp[:, :, -1, vs.tau])) * vs.maskT[:, :, -1] / 3991.86795711963 / settings.rho_0
    return dict(convection=np.asarray(vs.Nsqr[..., vs.tau] < 0),
        ice=(vs.temp[..., -1, vs.tau] * vs.maskT[..., -1] < -1.8)
            & (raw < 0),
        eligible=vs.maskT[..., -1] & (vs.temp[..., -1, vs.tau] >= -1.8))


def inventory(before, after, settings):
    t0, tm1, t1 = int(before['tau']), int(before['taum1']), int(after['tau'])
    volume = before['area_t'][2:-2, 2:-2, None].astype(LD) * before['dzt'].astype(LD) * before['maskT'][2:-2, 2:-2]
    result = {}
    for name in ('temp', 'salt'):
        old = before[name][2:-2, 2:-2, :, t0].astype(LD)
        new = after[name][2:-2, 2:-2, :, t1].astype(LD)
        surface = LD(settings['dt_tracer']) * np.sum(after['forc_' + name + '_surface'][2:-2, 2:-2].astype(LD)
            * before['area_t'][2:-2, 2:-2].astype(LD), dtype=LD)
        advection = LD(settings['dt_tracer']) * np.sum(volume * ((LD(1.5) + LD(settings['AB_eps']))
            * after['d' + name][2:-2, 2:-2, :, t0].astype(LD) - (LD(.5) + LD(settings['AB_eps']))
            * before['d' + name][2:-2, 2:-2, :, tm1].astype(LD)), dtype=LD)
        change = np.sum((new - old) * volume, dtype=LD)
        bound = 500 * np.finfo(before[name].dtype).eps * (np.sum((abs(new) + abs(old)) * volume, dtype=LD)
                                                       + abs(surface) + abs(advection) + 1)
        residual = change - surface - advection
        result[name] = dict(change=float(change), surface=float(surface), retained_AB_advection=float(advection),
                            residual=float(residual), recovery_bound=float(bound))
        assert abs(residual) <= bound, (name, result[name])
    return result


save()
try:
    report.update(producer=ref(__file__), specification=ref(SPEC_PATH), helper=SPEC['helper'])
    checked(SPEC['helper'])
    recovered = json.loads(checked(SPEC['GPU_operator_verification']).read_text())
    assert recovered['status'] == 'verified_saved_operator'
    assert recovered['complete_original_GPU_operator'] == SPEC['complete_GPU_operator']
    parent = json.loads(checked(SPEC['annual_parent']).read_text())
    local = json.loads(checked(SPEC['localization']).read_text())
    frozen = json.loads(checked(SPEC['frozen_step']).read_text())
    frame = next(row for row in local['snapshots'] if row['input_step'] == 250)
    assert frame == frozen['frame']
    snapshot = checked(frame['arrays'])
    cases = {row['label']: row for row in frozen['cases']}
    # The source direction is vertical mixing, not wind.
    source = checked(local['producer']).read_text()
    assert 'Response(ocean,jnp.array([8,9,4]),config)' in source
    assert "jnp.asarray([0.,1.,0.])" in source
    for name, digest in parent['provenance']['source_sha256'].items():
        if name.startswith('veros/'):
            assert ref(REPO / name)['sha256'] == digest, name
    report['source_hashes'] = {name: ref(REPO / name) for name in SPEC['source_inventory']}
    report['input'] = frame
    report['input_control'] = 'Original vertical-mixing actual pair; no wind perturbation or annual FD is evaluated.'
    settings, config = parent['settings'], parent['config']
    assert settings['enable_streamfunction'] and not any(settings[name] for name in
        ('enable_tke', 'enable_eke', 'enable_idemix', 'enable_partial_cells', 'enable_superbee_advection'))
    from veros import runtime_settings
    runtime_settings.update(backend='numpy', device='cpu', float_type='float64', linear_solver='scipy', diskless_mode=True, mpi_comm=None)
    assert np.finfo(LD).eps < np.finfo(float).eps
    report['precision'] = dict(float64_bits=np.finfo(float).nmant, longdouble_bits=np.finfo(LD).nmant,
        longdouble_itemsize=np.dtype(LD).itemsize, runtime_bypass='Private reference dtype slot before each native allocation; no public setting support changed.')
    started = time.perf_counter()
    solvers = ReferenceSolvers(checked(SPEC['complete_GPU_operator']))
    report['timing']['solver_setup_seconds'] = time.perf_counter() - started
    report['operator_lineage'] = SPEC['operator_lineage']
    held_model = held_observation = None
    for index, (label, source_label, dtype) in enumerate((('binary64-baseline', 'baseline', np.float64),
        ('extended-baseline', 'baseline', LD), ('extended-actual-vertical-plus', 'plus', LD),
        ('extended-actual-vertical-minus', 'minus', LD), ('extended-baseline-next-step', None, LD))):
        report['stage'] = label
        save()
        if index == 1:
            transformed = install_extended_solvers(solvers)
            path = OUT / 'reference_island_kernel.py'
            path.write_text(transformed + '\n')
            report['source_variants'].append(ref(path))
            # Conservative constant and wet-edge controls for the Thomas implementation.
            wet = np.ones((2, 2, 4), dtype=bool)
            wet[0, 0, :3] = False
            wet[1, 1] = False
            edge = wet & ~np.concatenate((np.zeros((2, 2, 1), bool), wet[..., :-1]), axis=-1)
            aa, cc = np.full(wet.shape, -.25, dtype=LD), np.full(wet.shape, -.25, dtype=LD)
            aa[edge] = 0
            cc[..., -1] = 0
            bb = 1 - aa - cc
            control = solvers.tdma(aa, bb, cc, np.full(wet.shape, 35, dtype=LD), wet, edge)
            check('masked constant-tracer Thomas control', np.max(abs(control[wet] - 35)) <= 1024 * np.finfo(LD).eps * 35, True)
        started = time.perf_counter()
        if source_label is not None:
            model, observation, transformed = restore_model(snapshot, source_label, frame, settings, config, solvers, dtype)
            path = OUT / ('ordinary_callbacks_' + str(index) + '.py')
            path.write_text(transformed + '\n')
            report['source_variants'].append(ref(path))
        else:
            model, observation = held_model, held_observation
        setup_seconds = time.perf_counter() - started
        state = model.state
        before = {name: np.asarray(value).copy() for name, value in payload(state).items()}
        input_ref = arrays(label + '-input', before)
        branch_before = branches(state)
        report['model_calls'] += 1
        assert report['model_calls'] <= 5 and report['AD_calls'] == 0
        started = time.perf_counter()
        model.step(state)
        step_seconds = time.perf_counter() - started
        assert state._solver_residual_ok and int(state._reference_failure_code) == 0
        after = payload(state)
        for name, value in after.items():
            value = np.asarray(value)
            assert np.isfinite(value).all(), name
            if value.dtype.kind == 'f':
                assert value.dtype == np.dtype(dtype), (name, value.dtype, dtype)
        endpoint_ref = arrays(label + '-endpoint', after)
        physical = inventory(before, after, settings)
        values = np.asarray(observation.observe(SimpleNamespace(variables=state.variables)))
        assert values.dtype == np.dtype(dtype) and np.isfinite(values).all()
        values_ref = arrays(label + '-observations', dict(values=values, **branch_before))
        row = dict(label=label, source_label=source_label, dtype=np.dtype(dtype).name, input=input_ref,
            endpoint=endpoint_ref, observations=values_ref, setup_seconds=setup_seconds, native_step_seconds=step_seconds,
            physical_inventory=physical, absolute_time=float(state.variables.time), iteration=int(state.variables.itt),
            timers={name: timer.total_time for name, timer in state.timers.items()})
        report['cases'].append(row)
        if source_label is not None:
            native_label = {'baseline': 'baseline', 'plus': 'actual-plus', 'minus': 'actual-minus'}[source_label]
            native = cases[native_label]
            row['archived_endpoint'] = native['arrays']
            comparisons = []
            with np.load(checked(native['arrays']), allow_pickle=False) as old:
                assert set(after) == set(old.files)
                for name, value in after.items():
                    if np.asarray(value).dtype.kind != 'f':
                        assert np.array_equal(value, old[name]), name
                    delta = np.asarray(value, dtype=LD) - old[name].astype(LD)
                    comparisons.append(dict(field=name, maximum_difference=float(np.max(abs(delta))), norm=float(norm(delta)),
                        relative_norm=float(norm(delta) / max(norm(old[name]), np.finfo(LD).tiny))))
            row['native_field_differences'] = comparisons
            expected = np.asarray(native['value'], dtype=LD)
            check(label + ' original observation primal criterion', np.allclose(values, expected, rtol=1e-10, atol=1e-9),
                  dict(maximum_difference=float(np.max(abs(values - expected))), rtol=1e-10, atol=1e-9))
        if index == 1:
            held_model, held_observation = model, observation
        save()
    report['solvers'] = dict(records=solvers.records, timing=solvers.timings)
    for index, sample in enumerate(solvers.samples):
        report.setdefault('linear_system_samples', []).append(dict(kind=sample['kind'], arrays=arrays('linear-sample-' + str(index),
            {name: value for name, value in sample.items() if name != 'kind'})))
    extended = [row['native_step_seconds'] for row in report['cases'] if row['dtype'] == np.dtype(LD).name]
    report.update(status='measured', stage='five_call_feasibility_complete',
        cost_basis=dict(maximum_extended_native_step_seconds=max(extended), mean_extended_native_step_seconds=sum(extended)/len(extended),
            annual_ordinary_steps=1800, provisional_native_only_annual_seconds=1800 * max(extended),
            caveat='Short frozen-step costs do not bound later annual branches, refinement or I/O. Fresh annual budget and admission required.'),
        decision='Only five-call ordinary extended-reference source/solver/carry/primal feasibility is measured. Preserved input perturbations are vertical mixing. Original wind twelve-group/Taylor/native-product failures remain unresolved; no annual or AD stage admitted.')
except Exception as error:
    report.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
finally:
    save()
print(json.dumps({name: report.get(name) for name in ('status', 'stage', 'seconds', 'model_calls', 'error')}, default=scalar), flush=True)
