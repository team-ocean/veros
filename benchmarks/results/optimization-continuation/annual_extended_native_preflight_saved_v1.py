"""Independent NumPy saved-array verification of ordinary precision preflight."""

import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
SPEC_PATH = ROOT / 'annual-extended-native-preflight-saved-v1-specification.json'
SPEC = json.loads(SPEC_PATH.read_text())
LD = np.longdouble
STARTED = time.perf_counter()
report = dict(status='running', model_calls=0, AD_calls=0, GPU_calls=0, cases=[], linear_samples=[], checks=0)


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])['sha256'] == item['sha256'], item['path']
    return Path(item['path'])


def norm(value):
    value = np.asarray(value, dtype=LD)
    return np.sqrt(np.sum(value * value, dtype=LD))


def check(condition, name):
    report['checks'] += 1
    assert condition, name


def projection(a, settings):
    """Direct physical weighted observations; no producer or model imports."""
    t = int(a['tau'])
    temperature, salinity = (a[name][..., t].astype(LD) for name in ('temp', 'salt'))
    dzt, area = a['dzt'].astype(LD), a['area_t'][2:-2, 2:-2].astype(LD)
    fraction = lambda grid: a['hfac' + grid].astype(LD) if 'hfac' + grid in a else a['mask' + grid].astype(LD)
    volume = area[..., None] * dzt * fraction('T')[2:-2, 2:-2]
    lon = (a['xt'][2:-2].astype(LD) + 180) % 360 - 180
    lat = a['yt'][2:-2].astype(LD)
    north = (lon[:, None] > -80) & (lon[:, None] < 20) & (lat[None, :] > 15) & (lat[None, :] < 65)
    south = np.broadcast_to((lat[None, :] > -65) & (lat[None, :] < -30), north.shape)
    profiles = []
    for region in (north, south):
        weights = volume * region[..., None]
        den = np.maximum(np.sum(weights, axis=(0, 1), dtype=LD), 1)
        for tracer, scale in ((temperature, .05), (salinity, .02)):
            profiles.extend(np.sum(tracer[2:-2, 2:-2] * weights, axis=(0, 1), dtype=LD) / den / LD(scale))
    def upper(frac):
        thickness = dzt * frac
        top = a['zt'].astype(LD) + dzt / 2
        return np.clip(top + 1000, 0, thickness) / np.maximum(thickness, LD(1e-20))
    cp_rho = LD(3991.86795711963) * LD(settings['rho_0'])
    heat = cp_rho * np.sum(temperature[2:-2, 2:-2] * volume * north[..., None]
                          * upper(fraction('T')[2:-2, 2:-2]), dtype=LD)
    section = int(np.argmin(abs(a['yu'].astype(LD) - 26)))
    dxt = a['dxt'][2:-2, None].astype(LD)
    cosine = LD(a['cosu'][section])
    face_area = dxt * cosine * dzt * fraction('V')[2:-2, section]
    flux = a['v'][2:-2, section, :, t].astype(LD) * face_area
    if settings['enable_skew_diffusion']:
        b = a['B1_gm'][2:-2, section].astype(LD)
        flux += np.concatenate((b[:, :1], b[:, 1:] - b[:, :-1]), axis=-1) * dxt * cosine * a['maskV'][2:-2, section]
    atlantic = (lon > -80) & (lon < 20)
    face_temperature = (temperature[2:-2, section] + temperature[2:-2, section + 1]) / 2
    heat_transport = cp_rho * np.sum(flux * face_temperature * atlantic[:, None], dtype=LD)
    amoc = -np.sum(flux * (1 - upper(fraction('V')[2:-2, section])) * atlantic[:, None], dtype=LD)
    lon_u = (a['xu'].astype(LD) + 180) % 360 - 180
    drake = int(np.argmin(abs(lon_u + 68)))
    drake_area = a['dyt'][2:-2, None].astype(LD) * dzt * fraction('U')[drake, 2:-2]
    acc = np.sum(a['u'][drake, 2:-2, :, t].astype(LD) * drake_area * ((lat > -63) & (lat < -53))[:, None], dtype=LD)
    return np.concatenate((np.asarray(profiles, dtype=LD), np.asarray([heat / LD(1e21), heat_transport / LD(1e14), acc / LD(1e6), amoc / LD(1e6)], dtype=LD)))


def predicates(a, settings):
    tau = int(a['tau'])
    time_value = a['time'] % (360 * 86400.)
    month = int(time_value // (30 * 86400.))
    following = (month + 1) % 12
    w1 = (time_value - 30 * 86400. * month) / (30 * 86400.)
    w0 = 1. - w1
    sst, qnec, qnet = (w0 * a[name][..., month] + w1 * a[name][..., following] for name in ('sst_clim', 'qnec', 'qnet'))
    raw = (qnet + qnec * (sst - a['temp'][..., -1, tau])) * a['maskT'][..., -1] / 3991.86795711963 / settings['rho_0']
    return dict(convection=a['Nsqr'][..., tau] < 0,
                ice=(a['temp'][..., -1, tau] * a['maskT'][..., -1] < -1.8) & (raw < 0),
                eligible=a['maskT'][..., -1] & (a['temp'][..., -1, tau] >= -1.8))


def inventory(a, b, settings):
    t0, old, t1 = int(a['tau']), int(a['taum1']), int(b['tau'])
    volume = a['area_t'][2:-2, 2:-2, None].astype(LD) * a['dzt'].astype(LD) * a['maskT'][2:-2, 2:-2]
    result = {}
    for name in ('temp', 'salt'):
        x, y = a[name][2:-2, 2:-2, :, t0].astype(LD), b[name][2:-2, 2:-2, :, t1].astype(LD)
        change = np.sum((y - x) * volume, dtype=LD)
        forcing = LD(settings['dt_tracer']) * np.sum(b['forc_' + name + '_surface'][2:-2, 2:-2].astype(LD) * a['area_t'][2:-2, 2:-2].astype(LD), dtype=LD)
        current = np.sum(b['d' + name][2:-2, 2:-2, :, t0].astype(LD) * volume, dtype=LD)
        previous = np.sum(a['d' + name][2:-2, 2:-2, :, old].astype(LD) * volume, dtype=LD)
        advection = LD(settings['dt_tracer']) * ((LD(1.5) + LD(settings['AB_eps'])) * current - (LD(.5) + LD(settings['AB_eps'])) * previous)
        bound = 500 * np.finfo(a[name].dtype).eps * (np.sum((abs(x) + abs(y)) * volume, dtype=LD) + abs(forcing) + abs(advection) + 1)
        error = change - forcing - advection
        check(abs(error) <= bound, name + ' surface plus retained AB budget')
        result[name] = dict(residual=float(error), bound=float(bound), retained_AB_advection=float(advection))
    return result


try:
    parent = json.loads(checked(SPEC['parent']).read_text())
    check(parent['status'] == 'measured' and parent['model_calls'] == 5 and parent['AD_calls'] == 0, 'complete five calls')
    check(ref(parent['producer']['path']) == parent['producer'], 'frozen producer')
    primary_spec = json.loads(checked(parent['specification']).read_text())
    checked(primary_spec['helper'])
    original = json.loads(checked(primary_spec['annual_parent']).read_text())
    frozen = json.loads(checked(primary_spec['frozen_step']).read_text())
    recovery = json.loads(checked(primary_spec['GPU_operator_verification']).read_text())
    check(recovery['status'] == 'verified_saved_operator' and recovery['complete_original_GPU_operator'] == primary_spec['complete_GPU_operator'], 'exact GPU operator lineage')
    for name, expected in original['provenance']['source_sha256'].items():
        if name.startswith('veros/'):
            check(ref(REPO / name)['sha256'] == expected, name)
    frame = primary_spec['actual_input']
    settings = original['settings']
    actual_cases = {row['label']: row for row in frozen['cases']}
    baseline_endpoint = None
    for index, row in enumerate(parent['cases']):
        with np.load(checked(row['input']), allow_pickle=False) as a, np.load(checked(row['endpoint']), allow_pickle=False) as b:
            check(set(a.files) == set(b.files), 'complete payload schema')
            expected_dtype = np.dtype(float) if index == 0 else np.dtype(LD)
            for label, arrays in (('before', a), ('after', b)):
                for name in arrays.files:
                    check(np.isfinite(arrays[name]).all(), label + ' finite ' + name)
                    if arrays[name].dtype.kind == 'f':
                        check(arrays[name].dtype == expected_dtype, label + ' full wider dtype ' + name)
            if row['source_label'] is not None:
                source_label = row['source_label']
                expected_names = set()
                with np.load(checked(frame['arrays']), allow_pickle=False) as source:
                    for name in source.files:
                        prefix = source_label + '_'
                        if name.startswith(prefix) and not name.startswith(prefix + 'parameter_'):
                            expected_names.add(name[len(prefix):])
                    check(set(a.files) == expected_names, 'entire original carry including diagnostics flags')
                    model_count = len(expected_names - {name for name in expected_names if name.startswith(('diagnostic_', 'carry_'))})
                    check(model_count == frame['variable_field_counts'][source_label] == 125, '125 native variables')
                    for name in a.files:
                        old = source[source_label + '_' + name]
                        check(np.array_equal(a[name].astype(old.dtype), old), 'lossless original payload ' + name)
                native_label = {'baseline': 'baseline', 'plus': 'actual-plus', 'minus': 'actual-minus'}[source_label]
                with np.load(checked(actual_cases[native_label]['arrays']), allow_pickle=False) as old:
                    check(set(old.files) == set(b.files), 'native endpoint complete schema')
                    field_rows = []
                    for name in b.files:
                        if old[name].dtype.kind != 'f':
                            check(np.array_equal(old[name], b[name]), 'all exact masks/integers ' + name)
                        delta = b[name].astype(LD) - old[name].astype(LD)
                        field_rows.append(dict(field=name, maximum_difference=float(np.max(abs(delta))), norm=float(norm(delta)),
                            relative_norm=float(norm(delta) / max(norm(old[name]), np.finfo(LD).tiny))))
            else:
                with np.load(checked(baseline_endpoint), allow_pickle=False) as previous:
                    check(set(a.files) == set(previous.files), 'reused carry complete schema')
                    for name in a.files:
                        check(np.array_equal(a[name], previous[name]), 'full baseline endpoint reused ' + name)
                field_rows = []
            check(int(b['itt']) == int(a['itt']) + 1 and b['time'] - a['time'] == settings['dt_tracer'], 'native phase and clock')
            check((int(b['taum1']), int(b['tau']), int(b['taup1'])) == (int(a['tau']), int(a['taup1']), int(a['taum1'])), 'native time rotation')
            check(int(b['carry_failure_code']) == 0 and int(b['carry_failed_iteration']) == -1, 'native status flags')
            with np.load(checked(row['observations']), allow_pickle=False) as saved:
                values = projection(b, settings)
                projection_error = float(np.max(abs(values - saved['values'].astype(LD))))
                check(saved['values'].dtype == expected_dtype, 'saved observation precision')
                check(np.allclose(values, saved['values'].astype(LD), rtol=1e-12, atol=1e-11), 'independent complete physical projection')
                branch = predicates(a, settings)
                for name, value in branch.items():
                    check(np.array_equal(value, saved[name]), 'independent ' + name + ' predicate')
                if row['source_label'] is not None:
                    check(np.allclose(values, actual_cases[native_label]['value'], rtol=1e-10, atol=1e-9), 'original endpoint observation criterion')
            budget = inventory(a, b, settings)
            report['cases'].append(dict(label=row['label'], model_variables=125, carry_payload_arrays=len(a.files),
                independent_observation_max_difference=projection_error,
                field_differences=field_rows, inventory=budget, all_predicates_verified=True))
            if index == 1:
                baseline_endpoint = row['endpoint']
    with np.load(checked(primary_spec['complete_GPU_operator']), allow_pickle=False) as operator:
        shape = operator['boundary_mask'].shape
        def action(value, absolute=False):
            result = np.zeros(shape, dtype=LD)
            for k, (di, dj) in enumerate(operator['offsets']):
                for i in range(shape[0]):
                    if 0 <= i + di < shape[0]:
                        start, stop = max(0, -int(dj)), min(shape[1], shape[1] - int(dj))
                        coefficient = operator['diagonal_' + str(k)][i, start:stop].astype(LD)
                        result[i, start:stop] += (abs(coefficient) if absolute else coefficient) * value[i + di, start + dj:stop + dj]
            return result
        kinds = {}
        for index, item in enumerate(parent['linear_system_samples']):
            with np.load(checked(item['arrays']), allow_pickle=False) as sample:
                kind = item['kind']
                kinds[kind] = kinds.get(kind, 0) + 1
                check(all(sample[name].dtype == np.dtype(LD) and np.isfinite(sample[name]).all() for name in sample.files), 'extended saved linear system')
                x, rhs = sample['solution'].astype(LD), sample['rhs'].astype(LD)
                if kind == 'pressure':
                    residual = action(x) - rhs
                    scale = action(abs(x), absolute=True) + abs(rhs)
                    difference = np.max(abs(residual - sample['residual']) / np.maximum(scale, np.finfo(LD).tiny))
                    check(difference <= 128 * np.finfo(LD).eps, 'independent pressure residual archive consistency')
                    precision = np.finfo(float).eps if kinds[kind] == 1 else np.finfo(LD).eps
                    backward = np.max(abs(residual) / np.maximum(scale, np.finfo(LD).tiny))
                    check(backward <= 128 * precision, 'pressure precision-specific backward error')
                    check(norm(residual) <= max(LD('1e-8'), 100 * np.finfo(float).eps * norm(rhs)), 'original native pressure physical residual')
                    relative = norm(residual) / max(norm(rhs), np.finfo(LD).tiny)
                    limit = 128 * precision
                    check(relative <= limit, 'pressure precision-specific relative residual')
                    with np.load(checked(parent['cases'][kinds[kind] - 1]['endpoint']), allow_pickle=False) as endpoint:
                        check(np.array_equal(endpoint['dpsi'][2:-2, 2:-2, int(endpoint['tau'])],
                            x[2:-2, 2:-2].astype(endpoint['dpsi'].dtype)), 'pressure sample is actual native interior solution')
                    error = float(relative)
                else:
                    matrix = sample['matrix'].astype(LD)
                    residual = np.sum(matrix * x[None, :], axis=1, dtype=LD) - rhs
                    scale = np.sum(abs(matrix) * abs(x)[None, :], axis=1, dtype=LD) + abs(rhs)
                    backward = np.max(abs(residual) / np.maximum(scale, np.finfo(LD).tiny))
                    check(backward <= 128 * np.finfo(LD).eps, 'independent ' + kind + ' residual')
                    error = float(backward)
                report['linear_samples'].append(dict(kind=kind, error=error, arrays=item['arrays']))
        check(kinds == dict(TDMA=75, island=4, pressure=5), 'all selected linear samples')
    monitored = parent['solvers']['records']
    check(sum(row['kind'] == 'TDMA' for row in monitored) == 25, 'producer full TDMA monitor count')
    for row in monitored:
        if row['kind'] == 'TDMA':
            check(row['componentwise_backward_error'] <= 128 * np.finfo(LD).eps and row['minimum_pivot'] > 0,
                  'producer full TDMA runtime monitor retained')
    report.update(status='verified', parent=SPEC['parent'], producer=ref(__file__), specification=ref(SPEC_PATH),
        coverage=dict(independent_pressure='All5 full stored pressure systems checked against exactGPUA64.',
            independent_island='All4 extended native island solves checked with full small matrices.',
            independent_TDMA='75selectedwetprofiles,3per25calls,includingmanufacturedcontrol; full25systemresiduals/pivots were producer runtime monitors,not independent saved reconstruction.',
            internal_dtype='All saved floatingcarry/samplearrays wider where required; allinternalTDMAcoeffdtype asserted by frozenproducer. Other unsavedscratchtypes are source-audited,not independently observed.'),
        decision='Five-call ordinary extended-reference saved source/input/carry/phase/projection/budget and stored linear-system checks verified. No annualwindFD,globalaccuracy or publicextendedprecision adoption follows. All previousfailures remain.')
except Exception as error:
    report.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
report['seconds'] = time.perf_counter() - STARTED
path = ROOT / 'annual-extended-native-preflight-saved-v1.json'
assert not path.exists()
path.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({name: report.get(name) for name in ('status', 'seconds', 'checks', 'error')}), flush=True)
