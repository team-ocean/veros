"""Independent continuous-event variational reference for incoming log energy."""
import numpy as np
import mpmath as mp


def tangent_reference(point, primal, args):
    mp.mp.dps = 80
    f = lambda x: mp.mpf(float(x))
    n = len(args["N"])
    N = [f(x) for x in args["N"]]
    M = [f(x) for x in args["M"]]
    previous = [f(x) for x in args["previous"]]
    bg = [f(x) for x in args["bg"]]
    fraction = f(args["fraction"])
    ratio = f(args["ratio"])
    floor = f(args["mu_floor"])
    a = [f(args["ck"]) * mp.sqrt(2 / x) for x in N]
    gamma = [f(args["ce"]) * mp.sqrt(x / 2) for x in N]
    eps = f(1e-12)
    count = int(primal["segment_count"])
    coefficients = []
    for si in range(count):
        A = mp.matrix([[f(x) for x in row] for row in args["Q"]])
        b = mp.matrix(n, 1)
        ms = []
        mc = []
        ks = []
        kc = []
        for j in range(n):
            probe = mp.mpf(str(point["segment_probe"][si, j]))
            raw = a[j] * probe
            Ri = N[j] / max(previous[j] / max(floor, raw), eps)
            Pr = max(1, min(10, f(6.6) * Ri))
            middle = 1 < Pr < 10 and raw > floor and previous[j] / max(floor, raw) > eps
            ts = mp.mpf(0) if middle else a[j] / Pr
            tc = previous[j] / (f(6.6) * N[j]) if middle else mp.mpf(0)
            below = ts * probe + tc < bg[j]
            ks.append((1 - fraction) * ts if below else ts)
            kc.append(fraction * bg[j] + (1 - fraction) * tc if below else tc)
            ms.append(a[j] if raw > floor else mp.mpf(0))
            mc.append(mp.mpf(0) if raw > floor else floor)
            if j == n - 1:
                ks[-1] = kc[-1] = mp.mpf(0)
            A[j, j] += M[j] * ms[-1] - ratio * N[j] * ks[-1] - gamma[j]
            b[j] = M[j] * mc[-1] + f(args["eke_rate"][j]) - ratio * N[j] * kc[-1]
        coefficients.append((A, b, ms, mc, ks, kc))
    continuity = []
    transversality = []
    for si in range(count - 1):
        E = mp.matrix([f(x) for x in primal["energy_path"][si + 1]])
        A, b, ms, mc, ks, kc = coefficients[si]
        B, c, ns, nc, ls, lc = coefficients[si + 1]
        left = A * E + b
        right = B * E + c
        scale = max(
            abs(M[j] * (ms[j] * E[j] + mc[j]))
            + abs(f(args["eke_rate"][j]))
            + ratio * N[j] * abs(ks[j] * E[j] + kc[j])
            + gamma[j] * E[j]
            + sum(abs(f(args["Q"][j, k])) * E[k] for k in range(n))
            for j in range(n)
        )
        continuity.append(float(max(abs(left[j] - right[j]) for j in range(n)) / scale))
        continuity.append(
            float(
                max(abs(ms[j] * E[j] + mc[j] - ns[j] * E[j] - nc[j]) for j in range(n))
                / max(ms[j] * E[j] + mc[j] for j in range(n))
            )
        )
        continuity.append(
            float(
                max(abs(ks[j] * E[j] + kc[j] - ls[j] * E[j] - lc[j]) for j in range(n))
                / max(ks[j] * E[j] + kc[j] for j in range(n))
            )
        )
        for j in range(n):
            if primal["segment_event_threshold"][si, j] > 0:
                threshold = primal["segment_event_threshold"][si, j]
                sign = 1 if primal["energy_path"][si, j] < threshold else -1
                transversality.append(float(sign * left[j] / scale))
    delta = mp.matrix([f(x) for x in args["energy"]])
    mom = mp.matrix(n, 4)
    for si, (A, b, ms, mc, ks, kc) in enumerate(coefficients):
        duration = f(primal["segment_dt"][si])
        next_delta = mp.expm(A * duration) * delta
        integral = mp.lu_solve(A, next_delta - delta)
        for j in range(n):
            mom[j, 0] += integral[j]
            mom[j, 1] += ms[j] * integral[j]
            mom[j, 2] += ks[j] * integral[j]
            mom[j, 3] += gamma[j] * integral[j]
        delta = next_delta
    fields = dict(
        end=np.array([str(x) for x in delta]),
        **{
            key: np.array([str(mom[j, c] / f(args["total"])) for j in range(n)])
            for c, key in enumerate(("mean", "mean_mu", "mean_kh", "heat"))
        }
    )
    return fields, dict(
        maximum_relative_event_continuity_gap=max(continuity, default=0.0),
        minimum_normalized_event_transversality=min(transversality, default=1.0),
    )
