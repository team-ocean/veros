"""Bounded four-layer screening of a joint mean-energy production rule."""
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.optimize import root

B = Path(__file__).resolve().parent
SP = B / 'continuous-production-column-v1-specification.json'
SPEC = json.loads(SP.read_text())
OUT = B / 'continuous-production-column-v1.json'
assert not OUT.exists()
START = time.perf_counter()
report = dict(status='running', shadow_steps=0, column_steps=0, new_native_steps=0,
              AD_calls=0, levels=[])


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path']) == item, item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item), allow_pickle=False) as data:
        return {n: data[n] for n in data.files}


def column(data):
    tau = int(data['tau'])
    return np.stack([data[n][2, 2, :, tau] for n in ('temp', 'salt', 'u', 'v', 'tke', 'Nsqr')])


def matrix(k, dt):
    flux = dt * k[:-1] / d[:-1]
    m = np.eye(4)
    for i in range(3):
        m[i, i] += flux[i] / h[i]
        m[i, i+1] -= flux[i] / h[i]
        m[i+1, i] -= flux[i] / h[i+1]
        m[i+1, i+1] += flux[i] / h[i+1]
    return m


def coefficients(state):
    energy, buoyancy = state[4:]
    length = np.maximum(settings['mxl_min'], np.minimum(np.sqrt(2*energy) / np.sqrt(np.maximum(1e-12, buoyancy)), limit))
    nominal = np.minimum(settings['kappaM_max'], settings['c_k'] * length * np.sqrt(energy))
    gamma = settings['c_eps'] * np.sqrt(energy) / length
    return nominal, gamma


def moments(energy, production, loss, dt):
    q = loss * dt
    phi = -np.expm1(-q) / q
    psi = (1-phi) / q
    return energy*np.exp(-q) + dt*production*phi, energy*phi + dt*production*psi


def updated_buoyancy(fields):
    value = settings['grav'] * (1.67e-4*np.diff(fields[0]) - .78e-3*np.diff(fields[1])) / d[:-1]
    return np.r_[value, value[-1]]


def advance(state, dt, joint):
    nominal, gamma = coefficients(state)
    energy = state[4]
    if not joint:
        velocities = np.linalg.solve(matrix(nominal, dt), state[2:4].T).T
        production = np.r_[nominal[:-1]*np.sum((np.diff(velocities, axis=1)/d[:-1])**2, axis=0), 0.]

    def trial(factor):
        kappa = nominal*np.r_[factor, 1.]
        if joint:
            fields = np.linalg.solve(matrix(kappa, dt), state[:4].T).T
            source = np.r_[kappa[:-1]*np.sum((np.diff(fields[2:4], axis=1)/d[:-1])**2, axis=0), 0.]
        else:
            fields = np.vstack((np.linalg.solve(matrix(kappa, dt), state[:2].T).T, velocities))
            source = production
        buoyancy = updated_buoyancy(fields)
        denominator = energy if joint else energy+dt*source
        loss = gamma + np.r_[nominal[:-1]*buoyancy[:-1]/denominator[:-1], 0.]
        if joint:
            endpoint, mean = moments(energy, source, loss, dt)
            target = mean[:-1]/energy[:-1]
        else:
            q = loss*dt
            target = -np.expm1(-q[:-1])/q[:-1]
            endpoint = (energy+dt*source)*np.exp(-q)
            mean = (energy+dt*source)*(-np.expm1(-q)/q)
        return target, np.vstack((fields, endpoint, buoyancy)), kappa, mean, source

    if joint:
        solution = root(lambda logf: np.log(trial(np.exp(logf))[0])-logf,
                        np.zeros(3), options=dict(xtol=1e-10, maxfev=100))
        factor = np.exp(solution.x)
    else:
        factor = np.ones(3)
        for _ in range(32):
            factor = trial(factor)[0]
    target, endpoint, kappa, mean, source = trial(factor)
    residual = float(np.max(abs(factor-target)))
    assert residual <= 1e-10, ('root', residual)
    assert np.all(np.isfinite(endpoint)) and np.min(endpoint[4:]) > 0
    return endpoint, np.stack((nominal, gamma, kappa, mean, source)), residual


try:
    checked(SPEC['producer'])
    assert json.loads(checked(SPEC['scalar_verification']).read_text())['status'] == 'verified'
    assert json.loads(checked(SPEC['native_verification']).read_text())['status'] == 'verified'
    parent = json.loads(checked(SPEC['native_parent']).read_text())
    level = parent['levels'][0]
    settings = level['settings']
    initial = read(level['initial'])
    h, d, z, zw = (initial[n] for n in ('dzt', 'dzw', 'zt', 'zw'))
    limit = np.minimum(-zw+d/2, initial['ht'][2, 2]+zw)
    state = column(initial)
    start = state.copy()
    errors = np.zeros(6)
    rows = [json.loads(line) for line in checked(level['journal']).read_text().splitlines()]
    assert len(rows) == 256
    for row in rows:
        state, _, _ = advance(state, 3600/256, False)
        reference = column(read(row['endpoint']))
        errors = np.maximum(errors, np.max(abs(state-reference), axis=1))
        assert np.allclose(state[:4], reference[:4], rtol=1e-11, atol=1e-11)
        assert np.allclose(state[4], reference[4], rtol=1e-11, atol=1e-15)
        assert np.allclose(state[5], reference[5], rtol=1e-11, atol=1e-14)
        report['shadow_steps'] += 1
    report['shadow_maximum_absolute_errors'] = dict(zip(('T','S','U','V','E','N2'), errors.tolist()))
    # Source-free compatibility covers physical fields and heat; mean viscosity is a new convention.
    pilot = json.loads(checked(SPEC['native_pilot']).read_text())['cases'][0]
    zero_start, zero_reference = column(read(pilot['initial'])), column(read(pilot['endpoint']))
    zero_end, zero_aux, _ = advance(zero_start, 3600/256, True)
    assert np.allclose(zero_end, zero_reference, rtol=1e-11, atol=1e-14)
    report['zero_source_maximum_absolute_error'] = float(np.max(abs(zero_end-zero_reference)))
    report['column_steps'] += 1
    for count in SPEC['levels']+[1]:
        states, auxiliary, residuals = [start], [], []
        for index in range(count):
            endpoint, aux, residual = advance(states[-1], 3600/count, True)
            states.append(endpoint); auxiliary.append(aux); residuals.append(residual)
            report['column_steps'] += 1
        path = B/f'continuous-production-column-v1-steps-{count}.npz'
        assert not path.exists()
        np.savez_compressed(path, states=np.array(states), auxiliary=np.array(auxiliary),
                            residuals=np.array(residuals), h=h, d=d, z=z, limit=limit,
                            area_sum=np.sum(initial['area_t'][2:4, 2:4]))
        report['levels'].append(dict(steps=count, dt_seconds=3600/count, trajectory=ref(path)))
    report.update(status='measured', producer=ref(__file__), specification=ref(SP),
                  decision='Shadow matches saved native trajectory. Joint rule awaits independent column energy and unchanged temporal-gate reconstruction; no native binding or derivatives admitted by this report alone.')
except Exception as error:
    report.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
report['seconds'] = time.perf_counter()-START
OUT.write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps({n:report.get(n) for n in ('status','shadow_steps','column_steps','seconds','error')}), flush=True)
