"""Independent integration split at crossings found by the full-law ODE."""
from types import FunctionType

import numpy as np
from scipy.integrate import solve_ivp

from eos5_preceding_shear_ode_v1 import integrate as smooth_step


def integrate(host, out, method, max_rhs=6000, *, lagged_shear):
    # The full-law checker normalizes each of its first n state variables by
    # incoming energy, with the same positive floor at every level.
    energy_scale = np.maximum(host["energy"], 1e-20)
    N = out["N"]
    a = float(host["ck"]) * np.sqrt(2 / N)
    prandtl = np.clip(6.6 * (N / np.maximum(lagged_shear, 1e-12)), 1, 10)
    viscosity = float(host["mu_floor"]) / a
    diffusivity = prandtl * host["bg"] / a
    thresholds = [(i, float(e / energy_scale[i])) for i, e in enumerate(viscosity)]
    thresholds.extend((i, float(e / energy_scale[i])) for i, e in enumerate(diffusivity[:-1]) if e > 0)

    def event(i, threshold):
        def crossing(_time, y):
            return y[i] - threshold

        return crossing

    events = [event(i, e) for i, e in thresholds]
    crossings = []

    def partitioned(rhs, interval, initial, **options):
        discovery = solve_ivp(rhs, interval, initial, events=events, max_step=1 / 32, **options)
        if not discovery.success:
            return discovery
        present = sorted(float(t) for ts in discovery.t_events for t in ts)
        left, finish = interval
        for instant in present:
            last = crossings[-1] if crossings else left
            if last + 32 * np.finfo(float).eps < instant < finish - 32 * np.finfo(float).eps:
                crossings.append(instant)
        count = discovery.nfev
        for right in (*crossings, finish):
            last_result = solve_ivp(rhs, (left, right), initial, **options)
            count += last_result.nfev
            if not last_result.success:
                return last_result
            left = right
            initial = last_result.y[:, -1]
        last_result.nfev = count
        return last_result

    audited = FunctionType(
        smooth_step.__code__,
        dict(smooth_step.__globals__, solve_ivp=partitioned),
        argdefs=smooth_step.__defaults__,
        closure=smooth_step.__closure__,
    )
    values, stats = audited(host, out, method, max_rhs, lagged_shear=lagged_shear)
    return values, dict(stats, independent_crossings=crossings)
