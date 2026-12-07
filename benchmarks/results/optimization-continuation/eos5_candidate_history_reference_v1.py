from eos5_column_reference_v2 import exact as binary_mpf
'Independent high-precision propagation of native lagged-Prandtl branches.'
import numpy as np
import mpmath as mp

def reference_mapping(v, energy0, data, s, bg, dt):
    mp.mp.dps = 80
    n = len(energy0)
    E = mp.matrix([binary_mpf(x) for x in energy0])
    mom = mp.matrix(n, 4)
    N = [binary_mpf(x) for x in v['N']]
    M = [binary_mpf(x) for x in v['M']]
    previous = [binary_mpf(x) for x in data['previous_source']]
    a = [mp.mpf(s['c_k']) * mp.sqrt(2 / x) for x in N]
    gamma = [mp.mpf(s['c_eps']) * mp.sqrt(x / 2) for x in N]
    fraction = binary_mpf(v['fraction'])
    ratio = mp.mpf(s['dt_tracer']) / mp.mpf(dt)
    floor = mp.mpf(s['kappaM_min'])
    eps = mp.mpf(1e-12)
    events = []
    for si, duration in enumerate(v['segment_dt']):
        time = binary_mpf(duration)
        A = mp.matrix([[binary_mpf(x) for x in row] for row in v['Q']])
        b = mp.matrix(n, 1)
        ms = []
        mc = []
        ks = []
        kc = []
        for j in range(n):
            probe = binary_mpf(v['segment_probe'][si, j])
            raw = a[j] * probe
            Ri = N[j] / max(previous[j] / max(floor, raw), eps)
            Pr = max(1, min(10, mp.mpf(6.6) * Ri))
            middle = 1 < Pr < 10 and raw > floor and (previous[j] / max(floor, raw) > eps)
            ts = mp.mpf(0) if middle else a[j] / Pr
            tc = previous[j] / (mp.mpf(6.6) * N[j]) if middle else mp.mpf(0)
            thermal = ts * probe + tc
            profile = binary_mpf(bg[j])
            below = thermal < profile
            ks.append((1 - fraction) * ts if below else ts)
            kc.append(fraction * profile + (1 - fraction) * tc if below else tc)
            ms.append(a[j] if raw > floor else mp.mpf(0))
            mc.append(mp.mpf(0) if raw > floor else floor)
            if j == n - 1:
                ks[-1] = kc[-1] = mp.mpf(0)
            A[j, j] += M[j] * ms[-1] - ratio * N[j] * ks[-1] - gamma[j]
            b[j] = M[j] * mc[-1] + binary_mpf(data['eke_rate'][j]) - ratio * N[j] * kc[-1]
        steady = mp.lu_solve(A, b)
        nextE = mp.expm(A * time) * (E + steady) - steady
        integral = mp.lu_solve(A, nextE - E - b * time)
        for j in range(n):
            mom[j, 0] += integral[j]
            mom[j, 1] += ms[j] * integral[j] + mc[j] * time
            mom[j, 2] += ks[j] * integral[j] + kc[j] * time
            mom[j, 3] += gamma[j] * integral[j]
            if v['segment_event_threshold'][si, j] > 0:
                pmin = max(1, min(10, mp.mpf(6.6) * N[j] * floor / previous[j])) if previous[j] > 0 else mp.mpf(10)
                candidates = [floor / a[j]]
                profile = binary_mpf(bg[j])
                middle = previous[j] / (mp.mpf(6.6) * N[j])
                if pmin < 10:
                    candidates.extend((pmin * middle / a[j], 10 * middle / a[j]))
                    heatcross = (pmin if profile <= middle else 10) * profile / a[j]
                else:
                    heatcross = 10 * profile / a[j]
                if j < n - 1:
                    candidates.append(heatcross)
                frozen = binary_mpf(v['segment_event_threshold'][si, j])
                threshold = min((x for x in candidates if x > 0), key=lambda x: abs(x - frozen))
                events.append(float(abs(nextE[j] - threshold) / threshold))
        E = nextE
    reference = dict(end=np.array([str(x) for x in E]), **{key: np.array([str(mom[j, c] / dt) for j in range(n)]) for c, key in enumerate(('mean', 'mean_mu', 'mean_kh', 'heat'))})
    comparisons = []
    relative = []
    for key in ('end', 'mean', 'mean_mu', 'mean_kh', 'heat'):
        exact = [mp.mpf(str(x)) for x in reference[key]]
        diff = np.array([float(binary_mpf(v[key][j]) - exact[j]) for j in range(n)])
        expected = np.array([float(x) for x in exact])
        comparisons.append(dict(moment=key, passed=bool(np.all(abs(diff) <= 1e-16 + 1e-11 * abs(expected))), maximum_absolute_error=float(np.max(abs(diff))), maximum_original_tolerance_fraction=float(np.max(abs(diff) / (1e-16 + 1e-11 * abs(expected))))))
        if key in ('mean_mu', 'mean_kh'):
            for j in range(n if key == 'mean_mu' else n - 1):
                relative.append(float(abs(mp.log(binary_mpf(v[key][j]) / exact[j]))))
    return (reference, comparisons, relative, max(events, default=0.0))
