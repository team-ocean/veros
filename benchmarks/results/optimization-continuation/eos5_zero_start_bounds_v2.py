"""Independent high-precision startup bounds at prepared column parameters."""
import numpy as np
import mpmath as mp
from eos5_column_reference_v2 import exact

def vector(x):
    return mp.matrix([exact(v) for v in x])

def startup_bounds(v, s, profile, report, check):
    n = len(v['N'])
    N = vector(v['N'])
    bg = vector(v['bg'])
    Q = mp.matrix([[exact(x) for x in row] for row in v['Q']])
    M = vector(v['M'])
    mu = exact(s['kappaM_min'])
    ck = exact(s['c_k'])
    ce = exact(s['c_eps'])
    ell = exact(s['mxl_min'])
    dt = exact(s['dt_mom'])
    tracer = exact(s['dt_tracer'])
    ratio = tracer / dt
    fraction = exact(v['fraction'])
    rate = vector(np.asarray(v['EKE_debit'] / np.longdouble(s['dt_mom']), dtype=float))
    rho = exact(s['rho_0'])
    area = exact(profile['area_t'])
    width = vector(profile['dzw'][int(profile['kbot']) - 1:])
    width[-1] /= 2
    weight = mp.matrix([rho * area * x for x in width])
    check(all((x > mp.mpf('1e-12') for x in N)) and all((x > 0 for x in bg[:-1])) and (fraction >= 0) and (fraction <= 1), 'stablepositivebackgroundandfraction')
    check(s['tke_mxl_choice'] == 2 and s['enable_Prandtl_tke'] and (not s['enable_tke_positive_diffusion']), 'sameconstitutivebranches')
    check(all((x >= 0 for x in rate)), 'nonnegativefiniteEKEpower')
    source = mp.matrix([M[j] * mu + rate[j] for j in range(n)])
    c = mp.matrix([source[j] - ratio * fraction * bg[j] * N[j] for j in range(n)])
    check(min(c) >= 0, 'exactbinaryzeroenergysupport')
    alpha = mp.matrix([ck * mp.sqrt(2 / x) for x in N])
    slope = mp.matrix([(1 - fraction) * alpha[j] / 10 if j < n - 1 else mp.mpf(0) for j in range(n)])
    gamma = mp.matrix([ce * mp.sqrt(x / 2) for x in N])
    threshold = mp.matrix([x * ell ** 2 / 2 for x in N])
    A = Q - mp.diag([ratio * N[j] * slope[j] + gamma[j] for j in range(n)])
    check(all((A[i, j] >= 0 for i in range(n) for j in range(n) if i != j)) and all((sum((A[i, j] for j in range(n))) < 0 for i in range(n))), 'strictlystableMetzlercomparison')
    defect = []
    heatgap = []
    khgap = []
    for j in range(n):
        K = ratio * N[j] * slope[j] * threshold[j]
        D = gamma[j] * threshold[j]
        disc = (K + D) ** 2 - 3 * D * K
        roots = [(K + D + sign * mp.sqrt(disc)) / (3 * D) for sign in (-1, 1)]
        points = [mp.mpf(0), mp.mpf(1)] + [x for x in roots if 0 < x < 1]
        poly = lambda x: -D * x ** 3 + (K + D) * x ** 2 - K * x
        defect.append(max((abs(poly(x)) for x in points)))
        heatgap.append(4 * D / 27)
        khgap.append(slope[j] * threshold[j] / 4)
    defect = mp.matrix(defect)
    heatgap = mp.matrix(heatgap)
    khgap = mp.matrix(khgap)
    inverse = mp.inverse(A)
    equilibrium = -inverse * c
    error_equilibrium = -inverse * defect
    upper = equilibrium + error_equilibrium
    raw = mp.matrix([ck * max(ell, mp.sqrt(2 * upper[j] / N[j])) * mp.sqrt(upper[j]) for j in range(n)])
    length = max((max(ell, mp.sqrt(2 * upper[j] / N[j])) for j in range(n)))
    check(min(equilibrium) >= 0 and min(error_equilibrium) >= 0 and (max(raw) < mu) and (length < min((exact(x) for x in v['h']))) and all((raw[j] / 10 < bg[j] for j in range(n - 1))), 'bootstrapfloor/background/geometricdomain')
    P = mp.expm(A * dt)
    report['MP_matrix_exponentials'] = 1
    K = inverse * (P - mp.eye(n))
    H = inverse * (K - dt * mp.eye(n))
    end = K * c
    mean = H * c / dt
    end_error = K * defect
    mean_error = H * defect / dt
    mean_mu = mp.matrix([mu] * n)
    mean_kh = mp.matrix([fraction * bg[j] + slope[j] * mean[j] if j < n - 1 else mp.mpf(0) for j in range(n)])
    heat = mp.matrix([gamma[j] * mean[j] for j in range(n)])
    kh_error = mp.matrix([slope[j] * mean_error[j] + khgap[j] for j in range(n)])
    heat_error = mp.matrix([gamma[j] * mean_error[j] + heatgap[j] for j in range(n)])
    work_error = sum((weight[j] * tracer * N[j] * kh_error[j] for j in range(n)))
    bank_error = mp.matrix([end_error[j] + dt * sum((abs(Q[j, k]) * mean_error[k] for k in range(n))) + tracer * N[j] * kh_error[j] + dt * heat_error[j] for j in range(n)])
    flow = Q * mean * dt
    scale = max((dt * source[j] + max(flow[j], 0) for j in range(n)))
    bank_bound = 500 * exact(np.finfo(float).eps) * scale
    report.update(minimum_length_m=float(ell), maximum_startup_threshold_specific_energy=float(max(threshold)), maximum_rawviscosity_to_floor=float(max(raw) / mu), maximum_length_to_minimum_layer=float(length / min((exact(x) for x in v['h']))), maximum_energy_end_error_bound=float(max(end_error)), maximum_energy_mean_error_bound=float(max(mean_error)), maximum_kh_mean_error_bound=float(max(kh_error)), maximum_heat_mean_error_bound=float(max(heat_error)), independent_work_error_bound_J=float(work_error), original_work_precision_J=0.01, local_bank_defect_bound=float(max(bank_error)), original_local_bank_bound=float(bank_bound))
    return {'end': end, 'mean': mean, 'mean_mu': mean_mu, 'mean_kh': mean_kh, 'heat': heat, 'end_error': end_error, 'mean_error': mean_error, 'kh_error': kh_error, 'heat_error': heat_error, 'work_error': work_error, 'bank_error': bank_error, 'bank_bound': bank_bound, 'equilibrium': equilibrium, 'error_equilibrium': error_equilibrium, 'upper': upper, 'A': A, 'c': c, 'defect': defect}
