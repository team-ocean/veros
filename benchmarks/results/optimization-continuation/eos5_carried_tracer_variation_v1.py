"""Independent 80-digit preparation and continuous-event variational equations."""
import numpy as np
import mpmath as mp


def exact(x):
    return x if isinstance(x, mp.mpf) else mp.mpf(float(x))


def cn_tangent(old, endpoint, k, dk, h, d, dt, incoming):
    n = len(h)
    A = mp.matrix(n, n)
    dA = mp.matrix(n, n)
    for j in range(n - 1):
        for matrix, q in ((A, k[j] / d[j]), (dA, dk[j] / d[j])):
            matrix[j, j] -= q / h[j]
            matrix[j, j + 1] += q / h[j]
            matrix[j + 1, j] += q / h[j + 1]
            matrix[j + 1, j + 1] -= q / h[j + 1]
    left = mp.eye(n) - dt / 2 * A
    right = (mp.eye(n) + dt / 2 * A) * mp.matrix(incoming)
    return mp.lu_solve(left, right + dt / 2 * dA * (mp.matrix(old) + mp.matrix(endpoint)))


def prepare_reference(host, direction, endpoints, eos, rate_tangent, incoming_tracer_tangent):
    mp.mp.dps = 80
    n = len(host["mu"])
    get = lambda key: [exact(x) for x in host[key]]
    mu, kh, h, d, width, bg, energy, previous, eke = (
        get(k) for k in ("mu", "kh", "h", "d", "width", "bg", "energy", "preceding_shear", "source_rate")
    )
    old = [[exact(a) + exact(b) for a, b in zip(host["high"][i], host["low"][i])] for i in range(2)]
    end = [[mp.mpf(str(x)) for x in endpoints[key]] for key in ("T", "S")]
    seed = list(map(exact, direction))
    dmu = [mu[j] * seed[j] for j in range(n)]
    dkh = [kh[j] * seed[n + j] for j in range(n - 1)] + [mp.mpf(0)]
    incoming = [list(map(exact, row)) for row in incoming_tracer_tangent]
    tangent = [
        cn_tangent(
            old[i],
            end[i],
            kh if i < 2 else mu,
            dkh if i < 2 else dmu,
            h,
            d,
            exact(host["dt_tracer"] if i < 2 else host["dt_mom"]),
            incoming[i],
        )
        for i in range(2)
    ]
    gravity, rho0 = exact(host["gravity"]), exact(host["rho0"])
    pressure = get("pressure")
    density_calls = 0
    derivative_queries = 0

    def density(S, T, P):
        nonlocal density_calls
        density_calls += 1
        return eos["gsw_rho"](S, T, P)

    def stratification(T, S, dT=None, dS=None):
        nonlocal derivative_queries
        values = []
        derivatives = []
        for j in range(n - 1):
            P = pressure[j]
            values.append(-gravity / rho0 * (density(S[j + 1], T[j + 1], P) - density(S[j], T[j], P)) / d[j])
            if dT is not None:
                lower = mp.diff(lambda alpha: density(S[j + 1] + alpha * dS[j + 1], T[j + 1] + alpha * dT[j + 1], P), 0)
                upper = mp.diff(lambda alpha: density(S[j] + alpha * dS[j], T[j] + alpha * dT[j], P), 0)
                derivative_queries += 2
                derivatives.append(-gravity / rho0 * (lower - upper) / d[j])
        values.append(values[-1])
        if derivatives:
            derivatives.append(derivatives[-1])
        return values, derivatives

    Nold, dNold = stratification(old[0], old[1], *incoming)
    Nnew, dNnew = stratification(end[0], end[1], tangent[0], tangent[1])
    N = [(x + y) / 2 for x, y in zip(Nold, Nnew)]
    dN = [(x + y) / 2 for x, y in zip(dNold, dNnew)]
    M = [mp.mpf(0)] * n
    dM = M.copy()
    Q = mp.matrix(n, n)
    dQ = mp.matrix(n, n)
    for j in range(n - 1):
        for matrix, c in (
            (Q, exact(host["alpha_tke"]) * (mu[j] + mu[j + 1]) / 2 / h[j + 1]),
            (dQ, exact(host["alpha_tke"]) * (dmu[j] + dmu[j + 1]) / 2 / h[j + 1]),
        ):
            matrix[j, j] -= c / width[j]
            matrix[j, j + 1] += c / width[j]
            matrix[j + 1, j] += c / width[j + 1]
            matrix[j + 1, j + 1] -= c / width[j + 1]
    ratio = exact(host["dt_tracer"]) / exact(host["dt_mom"])
    floor = exact(host["mu_floor"])
    source = [M[j] * floor + eke[j] for j in range(n)]
    dsource = list(map(exact, rate_tangent))
    fractions = [source[j] / (ratio * bg[j] * N[j]) for j in range(n - 1)]
    order = sorted(range(n - 1), key=lambda j: fractions[j])
    limiter = order[0]
    limited = fractions[limiter] < 1
    if limited:
        assert fractions[order[1]] > fractions[limiter]
        fraction = fractions[limiter] * (1 - 8 * exact(np.finfo(float).eps))
        dfraction = fraction * (dsource[limiter] / source[limiter] - dN[limiter] / N[limiter])
    else:
        fraction = mp.mpf(1)
        dfraction = mp.mpf(0)
    base = dict(
        n=n,
        N=N,
        M=M,
        Q=Q,
        bg=bg,
        fraction=fraction,
        ratio=ratio,
        energy=energy,
        lagged_shear=previous,
        eke_rate=eke,
        total=exact(host["dt_mom"]),
        ck=exact(host["ck"]),
        ce=exact(host["ce"]),
        mu_floor=floor,
    )
    variation = dict(
        energy=[mp.mpf(0)] * n,
        rate=dsource,
        N=dN,
        M=dM,
        Q=dQ,
        fraction=dfraction,
        cn=tangent,
        Nnew=dNnew,
        source0=dsource,
    )
    diagnostics = dict(
        MP_CN_tangent_solves=2,
        MP_density_evaluations=density_calls,
        MP_density_directional_queries=derivative_queries,
        background_limiter=limiter,
        background_limiter_relative_gap=float((fractions[order[1]] - fractions[limiter]) / fractions[limiter]),
        background_limited=limited,
    )
    return base, variation, diagnostics
