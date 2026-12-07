"""Native finite-bank derivatives on a coupled, strictly limited research tile."""
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

os.environ['JAX_PLATFORMS'] = 'cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from native_finite_energy_policy_v1 import install, simulation
from veros.core.numerics import calc_initial_conditions_kernel
from veros.routines import tracing_context

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / 'native-finite-energy-derivatives-v1-specification.json'
SPEC = json.loads(SPEC_PATH.read_text())
OUT = ROOT / 'native-finite-energy-derivatives-v1-cpu'
OUT.mkdir(exist_ok=False)
START = time.perf_counter()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


REPORT = dict(status='running', stage='setup', producer=ref(__file__),
              specification=ref(SPEC_PATH), policy=ref(ROOT / 'native_finite_energy_policy_v1.py'),
              evaluations=[], products=[], checks=[], native_evaluations=0, AD_calls=0,
              production_sources_changed=False)


def save():
    REPORT['seconds'] = time.perf_counter() - START
    (OUT / 'result.json').write_text(json.dumps(REPORT, indent=2) + '\n')


def check(name, passed, detail):
    REPORT['checks'].append(dict(name=name, passed=bool(passed), detail=detail))
    save()
    assert passed, name


def arrays(label, **values):
    path = OUT / (label + '.npz')
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in values.items()})
    return ref(path)


def request(label, *, ad=False):
    REPORT['stage'] = label
    REPORT['native_evaluations'] += 1
    REPORT['AD_calls'] += int(ad)
    n = REPORT['native_evaluations']
    a = REPORT['AD_calls']
    REPORT['maximum_column_TS_pairs'] = 4 * (50 * (n - a) + 60 * a)
    assert n <= 19 and a <= 4 and REPORT['maximum_column_TS_pairs'] <= 4096
    save()


save()
try:
    install(transport_diffusivity=1e6)
    model = simulation(prandtl=1., shear_amplitude=.4, unequal_banks=True)
    prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
    initial = prepared.pack(model.state)
    REPORT['settings'] = dict(model.state.settings.items())
    REPORT['initial'] = arrays('initial', **dict(initial.variables.items()))

    def controlled(z):
        vs = initial.variables
        mean = jnp.sum(vs.temp * vs.dzt[None, None, :, None], axis=2, keepdims=True) / jnp.sum(vs.dzt)
        carry = prepared.replace_variables(
            initial, tke=vs.tke * jnp.exp(z[0]), u=vs.u * jnp.exp(z[1]),
            temp=vs.temp + jnp.expm1(z[2]) * (vs.temp - mean) * vs.maskT[..., None])
        state = prepared._make_state(carry.variables)
        with tracing_context(), state.variables.unlock():
            state.variables.update(calc_initial_conditions_kernel(state))
        return carry._replace(variables=state.variables)

    def features(endpoint):
        vs = endpoint.variables
        interior = (slice(2, -2), slice(2, -2), slice(None), vs.tau)
        nominal = vs.kappaM / vs.Prandtlnumber
        factor = jnp.mean(vs.kappaH[2:-2, 2:-2, :-1] / nominal[2:-2, 2:-2, :-1], axis=-1)
        return jnp.concatenate((vs.temp[interior].ravel(), (vs.salt[interior] - 35).ravel(),
                                vs.u[interior].ravel(), vs.v[interior].ravel(),
                                (vs.tke[interior] / 1e-6).ravel(), factor.ravel()))

    def response(z):
        endpoint, _ = prepared.step(controlled(z))
        return features(endpoint)

    point = jnp.zeros(3)
    request('baseline')
    baseline_input = controlled(point)
    endpoint, _ = prepared.step(baseline_input)
    prepared.check_status(endpoint)
    baseline = np.asarray(features(endpoint))
    REPORT['baseline_input'] = arrays('baseline-input', **dict(baseline_input.variables.items()))
    REPORT['baseline_endpoint'] = arrays('baseline-endpoint', **dict(endpoint.variables.items()))
    REPORT['baseline_features'] = arrays('baseline-features', values=baseline)
    factors = baseline[-4:]
    check('finite limited baseline', np.isfinite(baseline).all() and np.all((factors > 0) & (factors < 1)),
          dict(factors=factors.tolist(), minimum_TKE=float(np.min(baseline[64:80] * 1e-6))))
    columns = []
    for index in range(3):
        request('JVP-' + str(index), ad=True)
        primal, tangent = jax.jvp(response, (point,), (jnp.eye(3)[index],))
        primal, tangent = np.asarray(primal), np.asarray(tangent)
        columns.append(tangent)
        REPORT['products'].append(dict(kind='JVP', index=index,
                                      arrays=arrays('JVP-' + str(index), primal=primal, tangent=tangent)))
        check('JVP primal replay ' + str(index), np.allclose(primal, baseline, rtol=1e-10, atol=1e-9)
              and np.isfinite(tangent).all(), dict(maximum_error=float(np.max(abs(primal - baseline)))))
    jacobian = np.stack(columns, axis=1)
    seed = np.cos(np.arange(len(baseline)) + .5)
    seed /= np.linalg.norm(seed)
    request('VJP', ad=True)
    primal, pullback = jax.vjp(response, point)
    gradient = np.asarray(pullback(jnp.asarray(seed))[0])
    REPORT['products'].append(dict(kind='VJP', arrays=arrays('VJP', primal=primal, seed=seed,
                                                          gradient=gradient, jacobian=jacobian)))
    target = seed @ jacobian
    check('complete native transpose', np.allclose(primal, baseline, rtol=1e-10, atol=1e-9)
          and np.isfinite(gradient).all() and np.allclose(gradient, target, rtol=1e-5, atol=1e-9),
          dict(gradient=gradient.tolist(), forward=target.tolist(), maximum_error=float(np.max(abs(gradient-target)))))
    for index in range(3):
        for epsilon in (1e-3, 3e-4):
            pair = []
            for sign in (1, -1):
                label = f'FD-{index}-{epsilon}-{sign}'
                request(label)
                z = np.eye(3)[index] * epsilon * sign
                start = controlled(jnp.asarray(z))
                final, _ = prepared.step(start)
                prepared.check_status(final)
                values = np.asarray(features(final))
                pair.append(values)
                REPORT['evaluations'].append(dict(label=label, index=index, epsilon=epsilon, sign=sign,
                    arrays=arrays(label, controls=z, features=values),
                    initial=arrays(label+'-input', **dict(start.variables.items())),
                    endpoint=arrays(label+'-endpoint', **dict(final.variables.items()))))
            fd = (pair[0] - pair[1]) / (2 * epsilon)
            bounds = [(0,16), (16,32), (32,48), (48,64), (64,80), (80,84)]
            errors = [float(np.linalg.norm(fd[a:b]-jacobian[a:b,index])) for a,b in bounds]
            norms = [float(np.linalg.norm(jacobian[a:b,index])) for a,b in bounds]
            check(f'finite differences {index} {epsilon}', all(e <= 1e-8+2e-3*n for e,n in zip(errors,norms)),
                  dict(errors=errors, norms=norms))
    for energy in (0., 1e-12):
        label = 'finite-exhaustion-' + str(energy)
        request(label)
        carry = prepared.replace_variables(initial, tke=initial.variables.tke * energy)
        final, _ = prepared.step(carry)
        prepared.check_status(final)
        values = np.asarray(features(final))
        REPORT['evaluations'].append(dict(label=label, energy_multiplier=energy,
            initial=arrays(label+'-input', **dict(carry.variables.items())),
            endpoint=arrays(label+'-endpoint', **dict(final.variables.items())),
            arrays=arrays(label, features=values)))
        check(label+' finite nonnegative banks', np.isfinite(values).all() and np.min(values[64:80])>=0,
              dict(minimum_TKE=float(np.min(values[64:80]*1e-6)), factors=values[-4:].tolist()))
    REPORT.update(status='measured', stage='complete', derivative_admission=True,
        decision='Native products and finite changes pass in this single strict limited two-column composition. Independent active-root and physical reconstruction remain required. No derivative is claimed at an active-set boundary, and no global or production adoption follows.')
except Exception as error:
    REPORT.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
finally:
    save()
print(json.dumps({k: REPORT[k] for k in ('status','stage','seconds')}), flush=True)
