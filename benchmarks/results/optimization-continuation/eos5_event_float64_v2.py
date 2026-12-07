"""Float64 prepared-column integration with continuous affine-cell bounds."""
import numpy as np
L=np.float64
def propagate(A, b, E, t):
    n = len(E)
    I = np.eye(n, dtype=L)
    t = L(t)
    norm = float(np.max(np.sum(abs(A), axis=1)) * abs(t))
    scale = max(0, int(np.ceil(np.log2(max(norm / 0.25, 1)))))
    step = t / L(2 ** scale)
    X = A * step
    term = I.copy()
    P = I.copy()
    C = I.copy()
    D = I / 2
    for k in range(1, 40):
        term = term @ X / k
        P += term
        C += term / (k + 1)
        D += term / ((k + 1) * (k + 2))
        if np.max(abs(term)) < np.finfo(L).eps / 100:
            break
    else:
        raise ValueError('matrix series did not resolve')
    C *= step
    D *= step * step
    for _ in range(scale):
        P, C, D = (P @ P, C + P @ C, 2 * D + C @ C)
    return (P @ E + C @ b, C @ E + D @ b)

def coefficients(E, N, previous, bg, fraction, s):
    E, N, previous, bg = (np.asarray(v, dtype=L) for v in (E, N, previous, bg))
    a = L(s['c_k']) * np.sqrt(2 / N)
    raw = a * E
    Ri = N / np.maximum(previous / np.maximum(L(1e-12), raw), L(1e-12))
    Pr = np.maximum(1, np.minimum(10, L(6.6) * Ri))
    middle = (Pr > 1) & (Pr < 10) & (raw > L(1e-12)) & (previous / np.maximum(L(1e-12), raw) > L(1e-12))
    turb_slope = np.where(middle, 0, a / Pr)
    turb_const = np.where(middle, previous / (L(6.6) * N), 0)
    turb = turb_slope * E + turb_const
    below = turb < bg
    kh_slope = np.where(below, (1 - L(fraction)) * turb_slope, turb_slope)
    kh_const = np.where(below, L(fraction) * bg + (1 - L(fraction)) * turb_const, turb_const)
    kh_slope[-1] = kh_const[-1] = 0
    mu_active = raw > L(s['kappaM_min'])
    return (np.where(mu_active, a, 0), np.where(mu_active, 0, L(s['kappaM_min'])), kh_slope, kh_const, Pr)

def thresholds(N, previous, bg, s):
    N, previous, bg = (np.asarray(v, dtype=L) for v in (N, previous, bg))
    a = L(s['c_k']) * np.sqrt(2 / N)
    out = []
    for j in range(len(N)):
        values = [L(s['kappaM_min']) / a[j]]
        pmin = max(L(1), min(L(10), L(6.6) * N[j] * L(1e-12) / previous[j])) if previous[j] > 0 else L(10)
        if pmin < 10:
            middle = previous[j] / (L(6.6) * N[j])
            values.extend((pmin * middle / a[j], 10 * middle / a[j]))
            heat_cross = (pmin if bg[j] <= middle else L(10)) * bg[j] / a[j]
        else:
            heat_cross = 10 * bg[j] / a[j]
        if j < len(N) - 1:
            values.append(heat_cross)
        out.append(np.unique(np.array([v for v in values if v > 0], dtype=L)))
    return out

def integrate(prepared, data, s):
    z = prepared
    n = z['n']
    N = z['N'].astype(L)
    Q = z['Q'].astype(L)
    M = z['M'].astype(L)
    bg = z['bg'].astype(L)
    fraction = L(z['fraction'])
    ratio = L(z['ratio'])
    previous = np.asarray(data['previous_source'], dtype=L)
    energy = np.asarray(data['energy'], dtype=L).copy()
    initial = energy.copy()
    a = L(s['c_k']) * np.sqrt(2 / N)
    gamma = L(s['c_eps']) * np.sqrt(N / 2)
    if not (np.all(energy > 0) and np.all(previous >= 0) and np.all(L(6.6) * N / L(1e-12) >= 10)):
        raise ValueError('positive/history/stratification assumptions fail')
    if not (np.max(np.sqrt(2 * energy / N)) < np.min(data['h']) and np.max(a * energy) < s['kappaM_max']):
        raise ValueError('geometriclength or viscositycap active')
    bounds = thresholds(N, previous, bg, s)
    indices = np.array([np.searchsorted(bounds[j], energy[j], side='left') for j in range(n)])
    elapsed = L(0)
    total = L(s['dt_mom'])
    means = np.zeros((4, n), dtype=L)
    segments = []
    certificates = []
    all_decreasing = True
    times = [elapsed]
    path = [energy.copy()]
    for segment in range(4 * n + 1):
        probe = np.empty(n, dtype=L)
        for j in range(n):
            low = bounds[j][indices[j] - 1] if indices[j] > 0 else L(0)
            high = bounds[j][indices[j]] if indices[j] < len(bounds[j]) else np.inf
            probe[j] = (low + high) / 2 if np.isfinite(high) else max(2 * low, energy[j])
        ms, mc, ks, kc, Pr = coefficients(probe, N, previous, bg, fraction, s)
        A = Q + np.diag(M * ms - ratio * N * ks - gamma)
        b = M * mc + data['eke_rate'].astype(L) - ratio * N * kc
        decreasing = bool(np.all(A @ energy + b <= 0))
        all_decreasing &= decreasing
        remaining = total - elapsed
        end, integral = propagate(A, b, energy, remaining)
        pending = [(j, bounds[j][indices[j] - 1]) for j in range(n) if indices[j] > 0]

        def gap(point):
            return min(((point[j] - threshold) / threshold for j, threshold in pending))
        crossing = bool(pending) and gap(end) < 0
        if crossing:
            lo, hi = (L(0), remaining)
            for _ in range(80):
                mid = (lo + hi) / 2
                if mid == lo or mid == hi:
                    break
                point, _ = propagate(A, b, energy, mid)
                if gap(point) >= 0:
                    lo = mid
                else:
                    hi = mid
            duration = (lo + hi) / 2
            end, integral = propagate(A, b, energy, duration)
        else:
            duration = remaining
        # A Metzler matrix has a nonnegative exponential and integral C(t).
        # Bounds certify the candidate segment; they never alter physical energy.
        offdiag = A.copy()
        np.fill_diagonal(offdiag, 0)
        if np.any(offdiag < 0):
            raise ValueError('positive semigroup unavailable')
        # propagate(A, 0, I, t) returns exp(A*t), then its integral.
        _, C = propagate(A, np.zeros_like(A), np.eye(n), duration)
        eps = 500 * np.finfo(L).eps
        Cbound = abs(C) + eps * np.max(abs(C))
        d = A @ energy + b
        derr = eps * (abs(A) @ abs(energy) + abs(b))
        dl, du = d - derr, d + derr
        lower_state = energy + Cbound @ np.minimum(dl, 0) - eps * abs(energy)
        upper_state = energy + Cbound @ np.maximum(du, 0) + eps * abs(energy)
        ad = A @ d
        aderr = abs(A) @ derr + eps * (abs(A) @ abs(d))
        lower_derivative = dl + Cbound @ np.minimum(ad - aderr, 0)
        upper_derivative = du + Cbound @ np.maximum(ad + aderr, 0)
        lower_cell = np.array([bounds[j][indices[j]-1] if indices[j] else 0 for j in range(n)])
        upper_cell = np.array([bounds[j][indices[j]] if indices[j] < len(bounds[j]) else np.inf for j in range(n)])
        no_upward = (upper_state < upper_cell) | (upper_derivative <= 0)
        lower_resolved = (lower_cell == 0) | (lower_state > lower_cell) | (upper_derivative < 0) | (lower_derivative >= 0)
        domain = (lower_state > N * L(s['mxl_min'])**2 / 2) & (upper_state < N * L(np.min(data['h']))**2 / 2) & (a * upper_state < s['kappaM_max'])
        certificate = dict(decreasing=decreasing, duration=duration, lower_state=lower_state, upper_state=upper_state, lower_derivative=lower_derivative, upper_derivative=upper_derivative, lower_cell=lower_cell, upper_cell=upper_cell, no_upward=no_upward, lower_resolved=lower_resolved, domain=domain)
        certificates.append(certificate)
        if not np.all(no_upward & lower_resolved & domain):
            error = ValueError('affine interval branch not certified')
            error.certificate = certificate
            raise error
        if np.any(end < 0):
            raise ValueError('negative physicalenergy')
        event = np.zeros(n, dtype=L)
        old_indices = indices.copy()
        if crossing:
            for j in range(n):
                while indices[j] > 0 and end[j] <= bounds[j][indices[j] - 1] * (1 + 128 * np.finfo(L).eps):
                    event[j] = bounds[j][indices[j] - 1]
                    indices[j] -= 1
            if np.sum(indices) >= np.sum(old_indices):
                raise ValueError('historyevent transition unresolved')
        segments.append(dict(dt=duration, probe=probe, Pr=Pr, event=event))
        means[0] += integral
        means[1] += ms * integral + mc * duration
        means[2] += ks * integral + kc * duration
        means[3] += gamma * integral
        elapsed += duration
        energy = end
        times.append(elapsed)
        path.append(energy.copy())
        if not crossing:
            break
    else:
        raise ValueError('historyeventsegmentcap')
    if not np.all(np.sqrt(2 * energy / N) > s['mxl_min']):
        raise ValueError('minimumlength segment active')
    result = {k: v for k, v in z.items() if k in ('N', 'N1', 'M', 'Q', 'source0', 'th', 'tl', 'sh', 'sl', 'uh', 'ul', 'vh', 'vl')}
    result.update(end=energy, mean=means[0] / total, mean_mu=means[1] / total, mean_kh=means[2] / total, heat=means[3] / total, fraction=float(fraction), stage_minimum=float(np.min(path)), times=np.array(times), energy_path=np.array(path), segment_dt=np.array([x['dt'] for x in segments]), segment_probe=np.array([x['probe'] for x in segments]), segment_Pr=np.array([x['Pr'] for x in segments]), segment_event_threshold=np.array([x['event'] for x in segments]), segment_count=len(segments), initial_energy=initial, continuous_branch_certified=True, monotonicity_certified=all_decreasing, interval_lower_state=np.array([x["lower_state"] for x in certificates]), interval_upper_state=np.array([x["upper_state"] for x in certificates]), interval_lower_derivative=np.array([x["lower_derivative"] for x in certificates]), interval_upper_derivative=np.array([x["upper_derivative"] for x in certificates]), rhs_calls=0)
    return result
