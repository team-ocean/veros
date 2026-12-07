"""Verify the prescribed-density diagnostic using saved arrays only."""

import ast
import copy
import hashlib
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np
from passage_terminal_force_partition import linear_density_columns

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / 'passage-noadv-verification-v2-specification.json'
OUTPUT = ROOT / 'passage-noadv-verification-v2.json'
FIELD = 'passage_pressure_density_fixed'
LD = np.longdouble


def ref(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    return dict(path=str(path), sha256=digest.hexdigest())


def checked(item):
    assert ref(item['path']) == item, item['path']
    return Path(item['path'])


def bits(left, right):
    return left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()


def digest(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def function(path, name):
    return next(node for node in ast.parse(Path(path).read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == name)


def pressure(arrays, settings):
    rho = arrays[FIELD].astype(LD)
    heights = arrays['dzt'].astype(LD) * arrays['hfacT'].astype(LD)
    upper, slope = linear_density_columns(rho, heights, arrays['zw'].astype(LD))
    def integral(top, density, gradient, cell_height, face_height):
        answer = np.zeros_like(density)
        for fraction in (LD('.5') - 1 / np.sqrt(LD(12)), LD('.5') + 1 / np.sqrt(LD(12))):
            distance = fraction * face_height
            answer += (top + density * distance + gradient * distance * (cell_height - distance) / 2) / 2
        return answer
    pt = integral(upper, rho, slope, heights, heights) * (heights > 0)
    jumps = []
    for axis, fraction in ((0, 'hfacU'), (1, 'hfacV')):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        hf = arrays['dzt'].astype(LD) * arrays[fraction][lo].astype(LD)
        jump = (integral(upper[hi], rho[hi], slope[hi], heights[hi], hf)
                - integral(upper[lo], rho[lo], slope[lo], heights[lo], hf)) * (hf > 0)
        padding = [(0, 0)] * 3
        padding[axis] = (0, 1)
        jumps.append(np.pad(jump, padding))
    factor = LD(str(settings['grav'])) / LD(str(settings['rho_0']))
    return [value * factor for value in (pt, *jumps)]


def flow(arrays, r, previous_pressure=None):
    tau = int(arrays['tau'])
    face = 6 * r + 1
    u = arrays['u'][face, 2:-2, :, tau].astype(LD)
    area = arrays['dyt'][2:-2, None].astype(LD) * arrays['dzt'].astype(LD) * arrays['hfacU'][face, 2:-2]
    east, west = np.sum(np.maximum(u, 0) * area), np.sum(np.maximum(-u, 0) * area)
    region = (slice(2, 6 * r + 2), slice(2, -2))
    old = arrays['psi'][..., int(arrays['taum1'])] if previous_pressure is None else previous_pressure
    storage = np.sum(arrays['area_t'][region].astype(LD) * arrays['maskT'][region + (-1,)]
        * (arrays['psi'][region + (tau,)].astype(LD) - old[region].astype(LD))) / LD('9.81') / 75
    return np.asarray([east, west, east - west, min(east, west), storage], dtype=float) / 1e6


def main():
    assert not OUTPUT.exists()
    started = time.perf_counter()
    result = dict(status='running', producer=ref(__file__), specification=ref(SPEC_PATH), checks=[], runs=[],
        model_calls=0, AD_calls=0, GPU_calls=0, physical_adoption=False, original_failures_retained=True)
    def save():
        result['seconds'] = time.perf_counter() - started
        OUTPUT.write_text(json.dumps(result, indent=2) + '\n')
    def require(name, passed, detail=None):
        result['checks'].append(dict(name=name, passed=bool(passed), detail=detail))
        assert passed, name
    def close(name, actual, expected, rtol=1e-10, atol=1e-12):
        actual, expected = np.asarray(actual), np.asarray(expected)
        difference = float(np.max(abs(actual - expected)))
        require(name, np.allclose(actual, expected, rtol=rtol, atol=atol), dict(maximum_absolute_difference=difference, rtol=rtol, atol=atol))
    save()
    try:
        spec = json.loads(SPEC_PATH.read_text())
        for item in spec['bound_inputs']:
            checked(item)
        report = json.loads(checked(spec['report']).read_text())
        experiment_spec = json.loads(checked(report['specification']).read_text())
        guard = json.loads(checked(spec['experiment_guard']).read_text())
        require('measured complete guarded execution', report['status'] == 'measured' and report['stage'] == 'complete' and 'stop_reason' not in guard)
        require('exact ordinary and zero AD counts', (report['ordinary_steps'], report['coupled_reference_steps'], report['platform_baseline_steps'], report['prescribed_density_steps'], report['standalone_pressure_evaluations'], report['AD_calls'], report['optimization_calls']) == (770, 2, 384, 384, 4, 0, 0))
        parent = json.loads(checked(experiment_spec['coupled_report']).read_text())
        require('all original prerequisites passed', all(row['passed'] for row in report['checks'] if row['prerequisite']))
        for key in ('versions', 'runtime', 'python', 'executable', 'devices', 'native_extensions'):
            require('original runtime identity ' + key, report['provenance'][key] == parent['provenance'][key])
        require('declared changed host platform', report['provenance']['platform'] == experiment_spec['execution_platform'])
        compatibility = json.loads(checked(experiment_spec['source_compatibility']).read_text())
        with zipfile.ZipFile(report['provenance']['source_snapshot']) as archive:
            for name, sha in report['provenance']['source_sha256'].items():
                require('archived source ' + name, hashlib.sha256(archive.read(name)).hexdigest() == sha)
                if name.startswith('veros/') or name in ('benchmarks/ad_demos/passage_response.py', 'benchmarks/ad_demos/passage_pressure.py'):
                    require('unchanged numerical source ' + name, ref(name)['sha256'] == sha and (sha == parent['provenance']['source_sha256'][name] or name in compatibility['changed_numerical_sources']))
        # Verify the explicit numerical intervention rather than infer it from outputs.
        transform = report['momentum_advection_transform']
        original_momentum = function(checked(transform['original']), 'momentum_advection')
        changed_momentum = function(checked(transform['variant']), 'momentum_advection')
        additions = ast.parse('vs.du_adv = 0.0 * vs.du_adv\nvs.dv_adv = 0.0 * vs.dv_adv').body
        index = next(i for i, node in enumerate(changed_momentum.body) if ast.dump(node) == ast.dump(additions[0]))
        require('exact two zero-advection multipliers', ast.dump(ast.Module(body=changed_momentum.body[index:index+2], type_ignores=[])) == ast.dump(ast.Module(body=additions, type_ignores=[])))
        del changed_momentum.body[index:index+2]
        require('all other momentum-advection AST identical', ast.dump(changed_momentum) == ast.dump(original_momentum))
        baseline_report = json.loads(checked(experiment_spec['advection_baseline_report']).read_text())
        require('two full platform replay controls', len(report['platform_controls']) == 2)
        for control in report['platform_controls']:
            horizontal = control['horizontal_refinement']
            prior = next(item for item in baseline_report['runs'] if item['horizontal_refinement'] == horizontal)
            require('platform replay 192 hashes h'+str(horizontal), len(control['samples']) == 192)
            with np.load(checked(control['velocity_archive']), allow_pickle=False) as actual, np.load(checked(prior['work_velocity_archive']), allow_pickle=False) as expected:
                require('platform full velocity schema h'+str(horizontal), set(actual.files) == set(expected.files) == {f'{n}-{i:03d}' for n in ('u','v') for i in range(192)})
                for i in range(192):
                    for name in ('u','v'):
                        a,b = actual[f'{name}-{i:03d}'], expected[f'{name}-{i:03d}']
                        require(f'platform h{horizontal} step{i+1} {name} bit replay', bits(a,b) and digest(a) == control['samples'][i]['velocity_sha256'][name])
            with np.load(checked(control['endpoint']), allow_pickle=False) as actual, np.load(checked(prior['endpoint']), allow_pickle=False) as expected:
                require('platform endpoint schema h'+str(horizontal), set(actual.files) == set(expected.files))
                for name in expected.files:require('platform endpoint full bits h'+str(horizontal)+' '+name, bits(actual[name],expected[name]))
        require('velocity archives remain in declared cap', sum(Path(item['velocity_archive']['path']).stat().st_size for item in report['platform_controls']) + sum(Path(item['work_velocity_archive']['path']).stat().st_size for item in report['runs']) <= experiment_spec['budget']['maximum_raw_velocity_archive_bytes'])
        setup = report['setup_transform']
        changed = function(setup['variant']['path'], 'simulation')
        parameter = next(node for node in ast.walk(changed) if isinstance(node, ast.FunctionDef) and node.name == 'set_parameter')
        additions = ast.parse('from veros.variables import Variable\nstate.var_meta["passage_pressure_density_fixed"] = Variable("Prescribed pressure density anomaly", ("xt", "yt", "zt"), "kg/m^3", time_dependent=False, write_to_restart=False)').body
        require('exact added external carry metadata', ast.dump(ast.Module(body=parameter.body[-2:], type_ignores=[])) == ast.dump(ast.Module(body=additions, type_ignores=[])))
        del parameter.body[-2:]
        require('all other factory AST unchanged', ast.dump(changed) == ast.dump(function(setup['prior_factory']['path'], 'simulation')))
        require('initialization AST unchanged', ast.dump(function(setup['initialization_variant']['path'], 'smooth_initial_tracers')) == ast.dump(function(setup['initialization_source']['path'], 'smooth_initial_tracers')))
        transformed = report['pressure_transform']
        changed = function(transformed['prescribed']['path'], 'prepare_forcing')
        calls = [node for node in ast.walk(changed) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'face_average_pressure']
        require('one exact dynamic prescribed density input', len(calls) == 1 and ast.dump(calls[0].args[0]) == ast.dump(ast.parse('vs.passage_pressure_density_fixed', mode='eval').body))
        calls[0].args[0] = ast.parse('vs.rho[..., vs.tau]', mode='eval').body
        require('all other pressure AST unchanged', ast.dump(changed) == ast.dump(function(transformed['coupled']['override']['path'], 'prepare_forcing')))
        # This audit reads syntax and saved arrays. It never imports or evaluates a Veros kernel.
        for row in report['runs']:
            r, cfg = row['horizontal_refinement'], row['settings']
            prefix = 'h' + str(r) + ' '
            original = next(item for item in parent['runs'] if item['horizontal_refinement'] == r)
            with np.load(row['initial']['path']) as a, np.load(original['initial']['path']) as old:
                require(prefix + 'original initial schema', len(old.files) == 93 and set(a.files) == set(old.files) | {FIELD})
                for name in old.files:
                    require(prefix + 'initial byte parity ' + name, bits(a[name], old[name]))
                initial = {name: a[name] for name in a.files}
            tau = int(initial['tau'])
            density_sha = digest(initial[FIELD])
            require(prefix + 'initial density byte parity', bits(initial[FIELD], initial['rho'][..., tau]))
            require(prefix + 'density hash', density_sha == row['external_density_sha256'])
            require(prefix + 'initial time and zero forces', int(initial['itt']) == 0 and float(initial['time']) == 0 and not np.any(initial['u']) and not np.any(initial['v']) and not np.any(initial['du']) and not np.any(initial['dv']) and not np.any(initial['coriolis_t']) and not np.any(initial['surface_taux']) and not np.any(initial['surface_tauy']))
            pt, ju, jv = pressure(initial, cfg)
            with np.load(row['coupled_initial_pressure']['path']) as raw, np.load(row['prescribed_initial_pressure']['path']) as imposed, np.load(original['hydrostatic']['path']) as old:
                for name in ('p_hydro', 'du', 'dv', 'forcing'):
                    require(prefix + 'all raw bytes ' + name, bits(raw[name], imposed[name]) and bits(raw[name], old[name]))
                close(prefix + 'Gaussian pressure quadrature', pt, raw['p_hydro'], atol=1e-9)
                for name, jump, width, metric, mask in (('du', ju, initial['dxu'][2:-2, None, None], initial['cost'][None, 2:-2, None], 'maskU'), ('dv', jv, initial['dyu'][None, 2:-2, None], 1, 'maskV')):
                    close(prefix + 'Gaussian full interior ' + name, -jump[2:-2, 2:-2] / width / metric * initial[mask][2:-2, 2:-2], raw[name][2:-2, 2:-2, :, tau])
            with np.load(row['coupled_reference_first']['path']) as coupled, np.load(row['prescribed_first']['path']) as fixed:
                require(prefix + 'all first-step schema', set(coupled.files) == set(fixed.files) == set(initial))
                for name in experiment_spec['first_step_momentum_fields']:
                    require(prefix + 'complete first-step bytes ' + name, bits(coupled[name], fixed[name]))
                first_flow = flow(fixed, r, initial['psi'][..., tau])
                close(prefix + 'first archived flow sample', first_flow, original['samples'][0]['flow_sv'])
                close(prefix + 'first prescribed sample', first_flow, row['samples'][0]['flow_sv'])
                fixed_pressure_sha = digest(coupled['p_hydro'])
                require(prefix + 'native pressure reference hash', fixed_pressure_sha == row['fixed_pressure_sha256'])
                for arrays in (coupled, fixed):
                    require(prefix + 'first external density bytes', bits(arrays[FIELD], initial[FIELD]))
                force_u = coupled['du'][..., int(coupled['taum1'])].astype(LD)
                force_v = coupled['dv'][..., int(coupled['taum1'])].astype(LD)
                first_u, first_v = (fixed[name][..., int(fixed['tau'])] for name in ('u', 'v'))
            volume_t = initial['area_t'][2:-2, 2:-2, None] * initial['dzt'] * initial['hfacT'][2:-2, 2:-2]
            inventory0 = np.asarray([np.sum(initial[name][2:-2, 2:-2, :, tau] * volume_t) for name in ('temp', 'salt')])
            close(prefix + 'initial inventory', inventory0, row['initial_inventory'], rtol=1e-14)
            area = np.sum(initial['dyt'][2:-2, None] * initial['dzt'] * initial['hfacU'][6 * r + 1, 2:-2])
            close(prefix + 'physical entrance area', area, 7e6, rtol=1e-14)
            with np.load(row['body_force_work_inputs']['path']) as work:
                for name, expected in (('b_u', force_u), ('b_v', force_v), ('initial_density', initial[FIELD]), ('volume_u', (initial['area_u'][..., None] * initial['dzt'] * initial['hfacU']).astype(LD)), ('volume_v', (initial['area_v'][..., None] * initial['dzt'] * initial['hfacV']).astype(LD))):
                    require(prefix + 'external work source values ' + name, work[name].shape == expected.shape and work[name].dtype == expected.dtype and np.array_equal(work[name], expected))
                vu, vv = work['volume_u'], work['volume_v']
            samples = row['samples']
            require(prefix + '192 complete input and output hash records', len(samples) == 192 and all(sample['step'] == i + 1 and sample['input_density_sha256'] == density_sha and sample['output_fixed_pressure_sha256'] == fixed_pressure_sha for i, sample in enumerate(samples)))
            old_u, old_v = (initial[name][..., tau].astype(LD) for name in ('u', 'v'))
            cumulative = LD(0)
            max_work_error, max_flow_error = 0., 0.
            ledger = []
            with np.load(row['work_velocity_archive']['path']) as velocity:
                require(prefix + 'complete streamed native velocities', set(velocity.files) == {f'{name}-{i:03d}' for name in ('u', 'v') for i in range(192)})
                for i, sample in enumerate(samples):
                    new_u, new_v = (velocity[f'{name}-{i:03d}'] for name in ('u', 'v'))
                    require(prefix + f'finite velocities {i + 1}', np.isfinite(new_u).all() and np.isfinite(new_v).all())
                    if i == 0:
                        require(prefix + 'first streamed bytes', bits(new_u, first_u) and bits(new_v, first_v))
                    weight = LD(str(1.5 + cfg['AB_eps'])) if i == 0 else LD(1)
                    increment = LD(str(cfg['rho_0'])) * 75 * weight * (np.sum(vu * (old_u + new_u.astype(LD)) / 2 * force_u) + np.sum(vv * (old_v + new_v.astype(LD)) / 2 * force_v))
                    cumulative += increment
                    close(prefix + f'external work increment {i + 1}', increment, sample['midpoint_external_body_force_work_increment_J'], rtol=1e-12, atol=1e-6)
                    close(prefix + f'external cumulative work {i + 1}', cumulative, sample['cumulative_external_body_force_work_J'], rtol=1e-12, atol=1e-6)
                    max_work_error = max(max_work_error, abs(float(increment) - sample['midpoint_external_body_force_work_increment_J']))
                    face = 6 * r + 1
                    face_area = initial['dyt'][2:-2, None].astype(LD) * initial['dzt'].astype(LD) * initial['hfacU'][face, 2:-2]
                    section = new_u[face, 2:-2].astype(LD)
                    east, west = (np.sum(np.maximum(sign * section, 0) * face_area) / 1e6 for sign in (1, -1))
                    actual = np.asarray([east, west, east - west, min(east, west)], dtype=float)
                    close(prefix + f'streamed transport {i + 1}', actual, sample['flow_sv'][:4])
                    max_flow_error = max(max_flow_error, float(np.max(abs(actual - sample['flow_sv'][:4]))))
                    f = sample['flow_sv']
                    residual = abs(f[2] + f[4])
                    close(prefix + f'storage record {i + 1}', residual, sample['storage_balance_residual_sv'])
                    require(prefix + f'zero momentum advection record {i + 1}', sample['maximum_momentum_advection_abs'] == 0)
                    require(prefix + f'native recorded gates {i + 1}', residual <= 1e-5 * max(f[0], f[1], abs(f[4]), 1e-6) and np.isfinite(sample['CFL']) and sample['CFL'] <= .5 and np.max(np.abs(sample['inventory_relative_drift'])) <= 1e-12)
                    ledger.append(dict(step=i + 1, increment_J=float(increment), cumulative_J=float(cumulative)))
                    old_u, old_v = new_u.astype(LD), new_v.astype(LD)
            with np.load(row['endpoint']['path']) as endpoint:
                end_tau = int(endpoint['tau'])
                require(prefix + 'endpoint density and pressure bytes', bits(endpoint[FIELD], initial[FIELD]) and digest(endpoint['p_hydro']) == fixed_pressure_sha)
                require(prefix + 'endpoint streamed velocities bytes', bits(endpoint['u'][..., end_tau], new_u) and bits(endpoint['v'][..., end_tau], new_v))
                require(prefix + 'native endpoint time', int(endpoint['itt']) == 192 and float(endpoint['time']) == 14400)
                for name in ('du_adv','dv_adv'): require(prefix + 'endpoint zero '+name, not np.any(endpoint[name]))
                for name,force in (('du',force_u),('dv',force_v)):
                    for slot in (int(endpoint['taum1']),int(endpoint['taup1'])):close(prefix + f'endpoint prescribed force only {name} slot{slot}', endpoint[name][...,slot], force)
                final = flow(endpoint, r)
                close(prefix + 'endpoint independent storage and flow', final, row['flow_sv'])
                inventory = np.asarray([np.sum(endpoint[name][2:-2, 2:-2, :, end_tau] * volume_t) for name in ('temp', 'salt')])
                drift = abs(inventory / inventory0 - 1)
                require(prefix + 'endpoint tracer inventory', np.max(drift) <= 1e-12)
                close(prefix + 'endpoint recorded inventory drift', drift, samples[-1]['inventory_relative_drift'], rtol=1e-10, atol=1e-14)
                gap = float(np.max(abs(endpoint['rho'][..., end_tau] - initial[FIELD])))
                close(prefix + 'endpoint native versus imposed density gap', gap, samples[-1]['native_tracer_density_vs_external_max_abs_kg_m3'])
            close(prefix + 'total signed external body work', cumulative, row['external_body_force_work_J'], rtol=1e-12, atol=1e-6)
            result['runs'].append(dict(horizontal_refinement=r, original_initial_byte_fields=93, first_step_complete_byte_fields=15, fixed_density_and_pressure_hash_records=192, independently_reconstructed_velocity_steps=192, entrance_area_m2=float(area), endpoint_flow_sv=final.tolist(), endpoint_inventory_relative_drift=drift.tolist(), endpoint_density_gap_kg_m3=gap, external_body_work_J=float(cumulative), maximum_work_increment_difference_J=max_work_error, maximum_streamed_transport_difference_Sv=max_flow_error, external_body_work_ledger=ledger))
            save()
        coarse, fine = (np.asarray(row['endpoint_flow_sv'])[[0, 1, 3]] for row in result['runs'])
        errors = abs((coarse - fine) / fine)
        close('spatial relative errors reconstructed', errors, report['prescribed_density_relative_errors'])
        passed = bool(np.all(errors <= .1))
        require('separate diagnostic decision faithfully recorded', passed == report['prescribed_density_ten_percent_screen'] and report['original_coupled_transport_gate_passes'] is False)
        result.update(status='verified', spatial_relative_errors=errors.tolist(), spatial_threshold=.1, spatial_screen_passed=passed,
            decision='The zero-momentum-advection intervention is independently reconstructed. Interpret the separate10%screen against the retained32%prescribed-density baseline. No original coupled gate, physical/energetic or continuum adoption follows.',
            scope='Source AST isolation of exactly two advection multipliers; independent all384platform-control velocity replays and full endpoints; initial/first-step parity, raw-pressure/zero-advection forces, all384intervention transports and signed midpoint external work. Work is not total energy closure.',
            limitations='Only initial, first-step and endpoint full density/pressure arrays were saved. The 384 intermediate input/output hash pairs and native CFL/inventory/storage gates are audited worker records bound to frozen source; full intermediate density, pressure, tracer and psi arrays cannot be reconstructed independently. No new model calls were used.')
    except Exception as error:
        result.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
    finally:
        save()
    print(json.dumps(dict(status=result['status'], seconds=result['seconds'], spatial_relative_errors=result.get('spatial_relative_errors'))))


if __name__ == '__main__':
    main()
