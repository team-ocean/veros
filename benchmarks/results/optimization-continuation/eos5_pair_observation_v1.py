"""Interval witnesses for discrete mixing work, applied to realised model states."""
from types import SimpleNamespace

import mpmath as mp
import numpy as np

from eos5_column_reference_v2 import exact, functions


def scalar(x):
    return mp.iv.mpf(exact(x))


def saved_float(x):
    """Enclose a quantity that was stored as a binary64 scalar."""
    lo = exact(np.nextafter(x, -np.inf))
    hi = exact(np.nextafter(x, np.inf))
    return mp.iv.mpf([lo, hi])


def endpoints(x):
    return mp.mpf(x.a), mp.mpf(x.b)


def hull_error(witness, observed):
    lo, hi = endpoints(witness - scalar(observed))
    return max(abs(lo), abs(hi))


def thermodynamics(source):
    mp.mp.dps = 80
    mp.iv.dps = 60
    ops = SimpleNamespace(asarray=mp.iv.mpf, sqrt=mp.iv.sqrt, log=mp.iv.ln, maximum=max)
    eos = functions(source, ops)
    for key in eos:
        if key == "rho0" or (key.startswith("v") and key[1:].isdigit()):
            eos[key] = mp.iv.mpf(eos[key])
    return eos


def face_loss(old, new, thickness, area, rho):
    change = sum(
        scalar(h) * (scalar(u) - scalar(v)) * (scalar(u) + scalar(v)) / 2 for u, v, h in zip(old, new, thickness)
    )
    return change * scalar(area) * scalar(rho)


def mixing_witnesses(eos, geometry, initial, endpoint, native, ledger, assigned_loss):
    """Enclose work implied by density, pressure and the turbulent energy budget."""
    rho, gravity, area, dt = (scalar(geometry[k]) for k in ("rho", "gravity", "area", "dt_tracer"))
    h, d, p, width = ([scalar(x) for x in geometry[k]] for k in ("h", "d", "pressure", "width"))
    states = [
        [[scalar(a) + scalar(b) for a, b in zip(pair[0], pair[1])] for pair in zip(s["high"], s["low"])]
        for s in (initial, endpoint)
    ]
    for t, s in states:
        if not all(mp.mpf(T.a) > -12 and mp.mpf(S.a) > mp.mpf(".1") for T, S in zip(t, s)):
            raise ValueError("the pressure integral requires unclamped temperature and salinity")

    eos_work = mp.iv.mpf(0)
    for j, (kh, P) in enumerate(zip(native["input_kh"][:-1], p)):
        difference = sum(eos["gsw_rho"](s[j + 1], t[j + 1], P) - eos["gsw_rho"](s[j], t[j], P) for t, s in states)
        stability = -gravity / rho * difference / (2 * d[j])
        eos_work += rho * area * dt * scalar(kh) * stability * width[j]

    old, new = states
    enthalpy = (
        rho
        * area
        * sum(
            thickness
            * (eos["gsw_dyn_enthalpy"](new[1][j], new[0][j], P) - eos["gsw_dyn_enthalpy"](old[1][j], old[0][j], P))
            for j, (thickness, P) in enumerate(zip(h, p))
        )
    )
    pressure_work = enthalpy - saved_float(ledger["nonlinear_pressure_conversion_J"])
    transport = sum(
        width[i] * sum(scalar(q) * scalar(E) for q, E in zip(row, native["mean"])) for i, row in enumerate(native["Q"])
    )
    budget_work = assigned_loss + rho * area * (
        sum(
            w * (scalar(E0) - scalar(E1) + scalar(D0) - scalar(D1) - scalar(geometry["dt_mom"]) * scalar(heat))
            for w, E0, E1, D0, D1, heat in zip(
                width, initial["energy"], endpoint["energy"], initial["EKE"], endpoint["EKE"], native["heat"]
            )
        )
        + scalar(geometry["dt_mom"]) * transport
    )
    return dict(density=eos_work, pressure=pressure_work, turbulence=budget_work), enthalpy
