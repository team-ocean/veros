"""Independent variational equation for the preceding-shear mixing law."""
import numpy as np
import mpmath as mp


from eos5_column_reference_v2 import exact


def event_reference(base, variation, primal):
    n = base["n"]
    N = base["N"]
    M = base["M"]
    previous = base["lagged_shear"]
    bg = base["bg"]
    fraction = base["fraction"]
    ratio = base["ratio"]
    dN = variation["N"]
    dM = variation["M"]
    dfraction = variation["fraction"]
    floor = base["mu_floor"]
    E = mp.matrix(base["energy"])
    D = mp.matrix(variation["energy"])
    mom = mp.matrix(n, 4)
    dmom = mp.matrix(n, 4)
    continuity = []
    transversality = []
    coefficients = []
    for si in range(int(primal["segment_count"])):
        A = base["Q"].copy()
        dA = variation["Q"].copy()
        b = mp.matrix(n, 1)
        db = mp.matrix(n, 1)
        ms = []
        mc = []
        ks = []
        kc = []
        dms = []
        dks = []
        dkc = []
        gamma = []
        dgamma = []
        probe = [exact(x) for x in (primal["energy_path"][si] + primal["energy_path"][si + 1]) / 2]
        for j in range(n):
            a = base["ck"] * mp.sqrt(2 / N[j])
            da = -a * dN[j] / (2 * N[j])
            g = base["ce"] * mp.sqrt(N[j] / 2)
            dg = g * dN[j] / (2 * N[j])
            raw = a * probe[j]
            assert raw > exact(1e-12)
            raw_Pr = exact(6.6) * N[j] / max(previous[j], exact(1e-12))
            Pr = max(1, min(10, raw_Pr))
            ts = a / Pr
            shear_eps = exact(1e-12)
            shear_slope = variation["lagged_shear"][j]
            assert previous[j] != shear_eps or shear_slope == 0
            d_log_shear = shear_slope / previous[j] if previous[j] > shear_eps else 0
            d_log_pr = dN[j] / N[j] - d_log_shear
            assert raw_Pr not in (1, 10) or d_log_pr == 0
            dts = da / Pr - (ts * d_log_pr if 1 < raw_Pr < 10 else 0)
            tc = dtc = mp.mpf(0)
            if ts * probe[j] + tc < bg[j]:
                ks.append((1 - fraction) * ts)
                dks.append((1 - fraction) * dts - dfraction * ts)
                kc.append(fraction * bg[j] + (1 - fraction) * tc)
                dkc.append(dfraction * (bg[j] - tc) + (1 - fraction) * dtc)
            else:
                ks.append(ts)
                dks.append(dts)
                kc.append(tc)
                dkc.append(dtc)
            if j == n - 1:
                ks[-1] = dks[-1] = kc[-1] = dkc[-1] = mp.mpf(0)
            active = raw > floor
            ms.append(a if active else mp.mpf(0))
            dms.append(da if active else mp.mpf(0))
            mc.append(mp.mpf(0) if active else floor)
            gamma.append(g)
            dgamma.append(dg)
            A[j, j] += M[j] * ms[-1] - ratio * N[j] * ks[-1] - g
            dA[j, j] += dM[j] * ms[-1] + M[j] * dms[-1] - ratio * (dN[j] * ks[-1] + N[j] * dks[-1]) - dg
            b[j] = M[j] * mc[-1] + base["eke_rate"][j] - ratio * N[j] * kc[-1]
            db[j] = dM[j] * mc[-1] - ratio * (dN[j] * kc[-1] + N[j] * dkc[-1]) + variation["rate"][j]
        coefficients.append((A, b, ms, mc, ks, kc))
        duration = exact(primal["segment_dt"][si])
        G = mp.matrix(2 * n + 1, 2 * n + 1)
        for j in range(n):
            for k in range(n):
                G[j, k] = A[j, k]
                G[n + j, k] = dA[j, k]
                G[n + j, n + k] = A[j, k]
            G[j, 2 * n] = b[j]
            G[n + j, 2 * n] = db[j]
        new = mp.expm(G * duration) * mp.matrix(list(E) + list(D) + [mp.mpf(1)])
        newE = mp.matrix(list(new)[:n])
        newD = mp.matrix(list(new)[n : 2 * n])
        I = mp.lu_solve(A, newE - E - b * duration)
        J = mp.lu_solve(A, newD - D - dA * I - db * duration)
        for j in range(n):
            vals = (I[j], ms[j] * I[j] + mc[j] * duration, ks[j] * I[j] + kc[j] * duration, gamma[j] * I[j])
            dvals = (
                J[j],
                ms[j] * J[j] + dms[j] * I[j],
                ks[j] * J[j] + dks[j] * I[j] + dkc[j] * duration,
                gamma[j] * J[j] + dgamma[j] * I[j],
            )
            for k in range(4):
                mom[j, k] += vals[k]
                dmom[j, k] += dvals[k]
        E, D = newE, newD
    for si in range(len(coefficients) - 1):
        event = mp.matrix([exact(x) for x in primal["energy_path"][si + 1]])
        A, b, ms, mc, ks, kc = coefficients[si]
        C, c, ns, nc, ls, lc = coefficients[si + 1]
        left = A * event + b
        right = C * event + c
        scale = max(
            abs(left[j])
            + abs(right[j])
            + abs(M[j] * (ms[j] * event[j] + mc[j]))
            + ratio * N[j] * abs(ks[j] * event[j] + kc[j])
            + base["eke_rate"][j]
            for j in range(n)
        )
        continuity.append(float(max(abs(left[j] - right[j]) for j in range(n)) / scale))
        continuity.append(
            float(
                max(abs(ms[j] * event[j] + mc[j] - ns[j] * event[j] - nc[j]) for j in range(n))
                / max(ms[j] * event[j] + mc[j] for j in range(n))
            )
        )
        continuity.append(
            float(
                max(abs(ks[j] * event[j] + kc[j] - ls[j] * event[j] - lc[j]) for j in range(n))
                / max(ks[j] * event[j] + kc[j] for j in range(n))
            )
        )
        for j in range(n):
            if primal["segment_event_threshold"][si, j] > 0:
                threshold = primal["segment_event_threshold"][si, j]
                direction = 1 if primal["energy_path"][si, j] < threshold else -1
                transversality.append(float(direction * left[j] / scale))
    values = dict(
        end=list(E),
        **{
            key: [mom[j, k] / base["total"] for j in range(n)]
            for k, key in enumerate(("mean", "mean_mu", "mean_kh", "heat"))
        }
    )
    tangent = dict(
        end=list(D),
        **{
            key: [dmom[j, k] / base["total"] for j in range(n)]
            for k, key in enumerate(("mean", "mean_mu", "mean_kh", "heat"))
        }
    )
    diagnostics = dict(
        MP_augmented_exponentials=len(coefficients),
        maximum_event_continuity_gap=max(continuity, default=0.0),
        minimum_event_transversality=min(transversality, default=1.0),
    )
    return values, tangent, diagnostics
