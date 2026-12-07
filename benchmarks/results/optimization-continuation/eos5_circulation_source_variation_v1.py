"""Independent source variation at an accepted zero-start conditional."""
import numpy as np
import mpmath as mp
from eos5_column_reference_v2 import exact

def source_variation(base, partial, host, weights, report, check, snapshot, save):
    mp.mp.dps = 80
    n = len(host['h'])
    N = [exact(x) for x in base['N']]
    M = [exact(x) for x in base['M']]
    Q = mp.matrix([[exact(x) for x in row] for row in base['Q']])
    mu = exact(host['mu_floor'])
    ck = exact(host['ck'])
    ce = exact(host['ce'])
    frac = exact(base['fraction'])
    dt = exact(host['dt_mom'])
    ratio = exact(host['dt_tracer']) / dt
    bg = [exact(x) for x in host['bg']]
    rate = [exact(x) for x in host['eke_rate']]
    ratios = [(M[j] * mu + rate[j]) / (ratio * bg[j] * N[j]) for j in range(n - 1)]
    order = sorted(range(n - 1), key=lambda j: ratios[j])
    limiter = order[0]
    gap = ratios[order[1]] - ratios[limiter]
    report.update(background_limiter=limiter, limiter_gap=float(gap))
    save()
    check(gap > 128 * exact(np.finfo(float).eps) * abs(ratios[limiter]) and frac < 1, 'uniquelimitedbackgroundbranch')
    df = (1 - 8 * exact(np.finfo(float).eps)) * 2 * M[limiter] * mu / (ratio * bg[limiter] * N[limiter])
    a = [ck * mp.sqrt(2 / x) for x in N]
    heat_rate = [ce * mp.sqrt(x / 2) for x in N]
    slope = [(1 - frac) * a[j] / 10 if j < n - 1 else mp.mpf(0) for j in range(n)]
    constant = [frac * bg[j] if j < n - 1 else mp.mpf(0) for j in range(n)]
    dslope = [-df * a[j] / 10 if j < n - 1 else mp.mpf(0) for j in range(n)]
    dconstant = [df * bg[j] if j < n - 1 else mp.mpf(0) for j in range(n)]
    A = Q - mp.diag([ratio * N[j] * slope[j] + heat_rate[j] for j in range(n)])
    dA = -mp.diag([ratio * N[j] * dslope[j] for j in range(n)])
    b = mp.matrix([M[j] * mu + rate[j] - ratio * N[j] * constant[j] for j in range(n)])
    db = mp.matrix([2 * M[j] * mu - ratio * N[j] * dconstant[j] for j in range(n)])
    aug = mp.zeros(2 * n + 1)
    for i in range(n):
        for j in range(n):
            aug[i, j] = A[i, j]
            aug[n + i, j] = dA[i, j]
            aug[n + i, n + j] = A[i, j]
        aug[i, 2 * n] = b[i]
        aug[n + i, 2 * n] = db[i]
    initial = mp.matrix([mp.mpf(0)] * (2 * n) + [mp.mpf(1)])
    sol = mp.expm(aug * dt) * initial
    report['MP_augmented_exponentials'] = 1
    end = mp.matrix(list(sol[:n]))
    dend = mp.matrix(list(sol[n:2 * n]))
    integ = mp.lu_solve(A, end - b * dt)
    dinteg = mp.lu_solve(A, dend - dA * integ - db * dt)
    mean = integ / dt
    dmean = dinteg / dt
    reference = {'end': list(dend), 'mean': list(dmean), 'mean_mu': [mp.mpf(0)] * n, 'mean_kh': [dconstant[j] + dslope[j] * mean[j] + slope[j] * dmean[j] for j in range(n)], 'heat': [heat_rate[j] * dmean[j] for j in range(n)]}
    report['independent_partial'] = snapshot('80digit-source-partial', {k: np.asarray(list(map(str, val))) for k, val in reference.items()})
    comparisons = []
    for key, val in reference.items():
        errors = [abs(exact(partial[key][j]) - val[j]) for j in range(n)]
        bounds = [mp.mpf('1e-16') + mp.mpf('1e-11') * abs(val[j]) for j in range(n)]
        comparisons.append(dict(moment=key, passed=all((x <= y for x, y in zip(errors, bounds))), maximum_error=float(max(errors))))
        report['independent_partial_comparisons'] = comparisons
        save()
        check(comparisons[-1]['passed'], 'originalindependentcirculationpartial ' + key)
    work_ref = sum((exact(weights[j]) * N[j] * reference['mean_kh'][j] for j in range(n)))
    work_error = exact(partial['work']) - work_ref
    report.update(independent_partial_work_error_J=float(work_error), independent_fraction_partial=float(df), native_fraction_partial=float(partial['fraction']))
    save()
    check(abs(work_error) <= mp.mpf('.01') and np.max(abs(partial['N'])) == 0 and (np.max(abs(partial['Q'])) == 0) and np.allclose(partial['M'], 2 * base['M'], rtol=1e-11, atol=1e-16), 'originalsourcevariationandindependentworkprecision')
