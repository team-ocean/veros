"""Finite response primitives around the saved native first limiting substep."""
from pathlib import Path
from decimal import Decimal as D, getcontext
import hashlib
import json
import time
import traceback

import numpy as np
import scipy
from scipy.linalg import expm

B = Path(__file__).resolve().parent
SP = B / 'native-background-compensated-primitives-v1-specification.json'
SPEC = json.loads(SP.read_text())
OUT = B / 'native-background-compensated-primitives-v1.json'
assert not OUT.exists()
START = time.perf_counter()
getcontext().prec = 90
result = dict(status='running', checks=0, new_native_steps=0, AD_calls=0, trials=[])


def ref(p):
    p = Path(p)
    return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path']) == item
    return Path(item['path'])


def read(item):
    with np.load(checked(item), allow_pickle=False) as z:
        return {n: z[n] for n in z.files}


def check(okay, name):
    result['checks'] += 1
    assert bool(okay), name


def cn_matrix(kappa):
    matrix = np.eye(4)
    for i in range(3):
        c = dt * kappa[i] / (2 * d[i])
        matrix[i, i] += c / h[i]
        matrix[i, i + 1] -= c / h[i]
        matrix[i + 1, i + 1] += c / h[i + 1]
        matrix[i + 1, i] -= c / h[i + 1]
    return matrix


def delta_matrix_action(delta_kappa, vector):
    action = np.zeros(4)
    for i in range(3):
        flux = dt * delta_kappa[i] * (vector[i] - vector[i + 1]) / (2 * d[i])
        action[i] += flux / h[i]
        action[i + 1] -= flux / h[i + 1]
    return action


def cn(old, kappa, surface=0.):
    rhs = old - delta_matrix_action(kappa, old)
    rhs[-1] += dt * surface / h[-1]
    return np.linalg.solve(cn_matrix(kappa), rhs)


def cn_response(old, baseline, kappa, delta_kappa):
    # M_p delta_x = -delta_M (old + baseline), with fixed initial state/forcing.
    return np.linalg.solve(cn_matrix(kappa + delta_kappa),
                           -delta_matrix_action(delta_kappa, old + baseline))


def transport(kappa):
    matrix = np.zeros((4, 4))
    for i in range(3):
        c = alpha * (kappa[i] + kappa[i + 1]) / (2 * h[i + 1])
        matrix[i, i] -= c / width[i]
        matrix[i, i + 1] += c / width[i]
        matrix[i + 1, i] += c / width[i + 1]
        matrix[i + 1, i + 1] -= c / width[i + 1]
    return matrix


def generator(matrix, source):
    augmented = np.zeros((9, 9))
    augmented[:4, :4] = dt * matrix
    augmented[:4, 8] = dt * source
    augmented[4:8, :4] = np.eye(4)
    return augmented


def primitive(delta_kappa, delta_fraction):
    kp = kappa + delta_kappa
    total = kappa + background * fraction * active
    delta_total = delta_kappa + background * delta_fraction * active
    delta_temp = cn_response(T0, Tb, total, delta_total)
    delta_salt = cn_response(S0 - S0[0], Sb - S0[0], total, delta_total)
    delta_u = cn_response(U0, Ub, kappa, delta_kappa)
    delta_v = cn_response(V0, Vb, kappa, delta_kappa)
    delta_N = g * (bt * np.diff(delta_temp) - bs * np.diff(delta_salt)) / d[:3]
    delta_N = np.r_[delta_N, delta_N[-1]]
    delta_mid = delta_N / 2
    np_mid = mid + delta_mid
    rb, rp = np.sqrt(mid), np.sqrt(np_mid)
    delta_a = -rate * delta_mid / (rp * (rp + rb))
    delta_gamma = gamma * delta_mid / (rb * (rp + rb))
    delta_loss = delta_gamma + active * (delta_a * mid + (rate + delta_a) * delta_mid)
    delta_grad_u = np.diff(delta_u) / (2 * d[:3])
    delta_grad_v = np.diff(delta_v) / (2 * d[:3])
    delta_source = np.r_[delta_kappa[:3] * (grad_u**2 + grad_v**2)
        + kp[:3] * (2 * grad_u * delta_grad_u + delta_grad_u**2
                    + 2 * grad_v * delta_grad_v + delta_grad_v**2), 0.]
    delta_q = transport(delta_kappa)
    delta_matrix = delta_q - np.diag(delta_loss)
    delta_G = generator(delta_matrix, delta_source)
    delta_G[4:8, :4] = 0.
    # Lower block evolves the finite difference, rather than subtracting endpoints.
    block = np.zeros((18, 18))
    block[:9, :9] = G
    block[9:, :9] = delta_G
    block[9:, 9:] = G + delta_G
    change = (expm(block) @ np.r_[initial, np.zeros(9)])[9:]
    delta_end, delta_mean = change[:4], change[4:8]
    work = dt * (delta_kappa * mid + kp * delta_mid) * active
    heat = dt * (delta_gamma * mean + (gamma + delta_gamma) * delta_mean)
    imports = dt * (delta_q @ mean + (q + delta_q) @ delta_mean)
    balance = dt * delta_source + imports - delta_end - work - heat
    return dict(delta_temp=delta_temp, delta_salt=delta_salt, delta_u=delta_u,
                delta_v=delta_v, delta_Nsqr=delta_N, delta_mid=delta_mid,
                delta_rate=delta_a, delta_gamma=delta_gamma, delta_production=delta_source,
                delta_energy=delta_end, delta_mean=delta_mean,
                delta_work=work, delta_heat=heat, delta_import=imports,
                physical_work_change_J=mass * np.dot(work, width),
                maximum_balance_specific=np.max(abs(balance)),
                transport_global_specific=np.dot(imports, width),
                temperature_inventory_change=np.dot(delta_temp, h),
                salt_inventory_change=np.dot(delta_salt, h))


def run():
    global dt, h, d, width, mass, g, bt, bs, alpha, background, T0, S0, U0, V0, E0
    global kappa, fraction, active, Tb, Sb, Ub, Vb, mid, rate, gamma, grad_u, grad_v
    global q, G, initial, mean
    checked(SPEC['producer'])
    parent = json.loads(checked(SPEC['reference']).read_text())
    pspec = json.loads(checked(parent['specification']).read_text())
    proof = json.loads(checked(SPEC['reference_verification']).read_text())
    check(proof['conditional_local_reference_admitted'], 'independent high precision reference')
    raw = json.loads(checked(pspec['native_report']).read_text())
    a, b = read(pspec['initial']), read(pspec['endpoint'])
    t0 = int(a['tau'])
    settings = raw['prefix_settings']
    dt = settings['dt_mom']
    h, d = a['dzt'], a['dzw']
    width = d.copy(); width[-1] /= 2
    mass = settings['rho_0'] * np.sum(a['area_t'][2:4, 2:4])
    g, bt, bs = settings['grav'], 1.67e-4, .78e-3
    alpha, background = settings['alpha_tke'], 2e-5
    T0, S0, U0, V0, E0 = [a[n][2, 2, :, t0] for n in ('temp', 'salt', 'u', 'v', 'tke')]
    kappa = b['kappaM'][2, 2]
    fraction = float(b['research_background_factor'][2, 2])
    active = np.array([1., 1., 1., 0.])
    total = kappa + background * fraction * active
    Tb, Sb = cn(T0, total, a['forc_temp_surface'][2, 2]), cn(S0-S0[0], total)+S0[0]
    Ub, Vb = cn(U0, kappa), cn(V0, kappa)
    N = g * (bt * np.diff(Tb) - bs * np.diff(Sb)) / d[:3]
    N = np.r_[N, N[-1]]
    mid = (a['Nsqr'][2, 2, :, t0] + N) / 2
    rate = settings['c_k'] * np.sqrt(2 / mid)
    gamma = settings['c_eps'] * np.sqrt(mid / 2)
    loss = gamma + active * rate * mid
    grad_u = np.diff((U0+Ub)/2) / d[:3]
    grad_v = np.diff((V0+Vb)/2) / d[:3]
    source = np.r_[kappa[:3] * (grad_u**2 + grad_v**2), 0.]
    q = transport(kappa)
    G = generator(q - np.diag(loss), source)
    initial = np.r_[E0, np.zeros(4), 1.]
    base = expm(G) @ initial
    mean = base[4:8]
    zero = primitive(np.zeros(4), 0.)
    check(all(np.all(np.asarray(v) == 0) for v in zero.values()), 'exact zero response')
    roots = {r['label']: r for r in parent['roots']}
    base_root = roots['baseline']
    for ray in pspec['rays']:
        root = roots['ideal-'+str(ray['epsilon'])+'-'+str(ray['sign'])]
        dk = np.array([float(D(p)-D(b)) for p, b in zip(root['kappa'], base_root['kappa'], strict=True)])
        df = float(D(root['fraction'])-D(base_root['fraction']))
        response = primitive(dk, df)
        check(np.all(response['delta_salt'] == 0), 'constant salinity response')
        check(abs(response['temperature_inventory_change']) < 1e-23, 'finite temperature inventory conservation')
        check(abs(response['maximum_balance_specific']) < 1e-24, 'finite physical energy balance')
        check(abs(response['transport_global_specific']) < 1e-24, 'finite transport conservation')
        result['trials'].append(dict(epsilon=ray['epsilon'], sign=ray['sign'],
            delta_kappa=dk.tolist(), delta_fraction=df,
            response={n: np.asarray(v).tolist() for n, v in response.items()}))
    result.update(status='measured', baseline_coefficients=dict(kappa=kappa.tolist(), fraction=fraction),
        baseline_profiles={n: v.tolist() for n,v in dict(temp=Tb,salt=Sb,u=Ub,v=Vb,energy=base[:4],mean=mean).items()},
        scope='Binary64 finite-response primitives at fixed native coefficient baseline and fixed physical input. Coefficient increments from verified ideal roots. Does not solve coupled increment constraints or reproduce finite native bisection. Original native full37step gate remains failed.')


try:
    run()
except Exception:
    result.update(status='failed', error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__), specification=ref(SP), seconds=time.perf_counter()-START,
        runtime=dict(numpy=np.__version__, scipy=scipy.__version__))
    OUT.write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','checks','seconds','error')}))
if result['status'] != 'measured':
    raise SystemExit(1)
