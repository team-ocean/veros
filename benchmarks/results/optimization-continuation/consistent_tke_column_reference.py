"""Independent references for continuous TKE energy routing and damping."""

import numpy as np
from scipy.optimize import brentq


def redistribute(power, energy, volume, dt, *, power_tangent=None, energy_tangent=None):
    """Route numerical power continuously, with an always-eligible surface.

    Interior work is C E+ / (E+ + dt |C|). Its magnitude is bounded by
    available energy per timestep. The scalar C preserves integrated work;
    the surface retains the reservoir used by the native correction.
    """
    positive = np.maximum(energy[..., :-1], 0)
    interior_volume = volume[..., :-1]
    surface_volume = np.sum(volume[..., -1])
    assert surface_volume > 0 and dt > 0

    def weights(rate):
        denominator = positive + dt * abs(rate)
        return np.divide(positive, denominator, out=np.zeros_like(positive), where=denominator > 0)

    def residual(rate):
        return rate * (surface_volume + np.sum(interior_volume * weights(rate))) - power

    if power == 0:
        rate = 0.0
    else:
        endpoint = power / surface_volume
        rate = brentq(residual, min(0.0, endpoint), max(0.0, endpoint), xtol=1e-30, rtol=1e-14)
    weight = weights(rate)
    work = np.empty_like(energy)
    work[..., :-1] = rate * weight
    work[..., -1] = rate
    if power_tangent is None:
        return work, rate
    # Differentiate the actual scalar conservation equation at fixed branches.
    denominator = positive + dt * abs(rate)
    energy_partial = np.divide(rate * dt * abs(rate), denominator**2,
                               out=np.zeros_like(positive), where=denominator > 0)
    dpositive = np.where(energy[..., :-1] > 0, energy_tangent[..., :-1], 0)
    rate_partial = weight**2
    drate = (power_tangent - np.sum(interior_volume * energy_partial * dpositive)) / (
        surface_volume + np.sum(interior_volume * rate_partial)
    )
    dwork = np.empty_like(energy)
    dwork[..., :-1] = rate_partial * drate + energy_partial * dpositive
    dwork[..., -1] = drate
    return work, rate, dwork, drate


def damped_column(diffusion, rates, rhs):
    """Solve A E + r max(E, 0) = rhs with a nonnegative surface.

    The active set starts with all damping terms. Negative cells lose their
    damping term. An implicit surface correction enforces the boundary bound.
    """
    active = np.ones(len(rhs), dtype=bool)
    for iteration in range(len(rhs) + 2):
        operator = diffusion + np.diag(rates * active)
        unconstrained = np.linalg.solve(operator, rhs)
        surface_active = unconstrained[-1] < 0
        constrained, constrained_rhs = operator.copy(), rhs.copy()
        if surface_active:
            constrained[-1] = 0
            constrained[-1, -1] = 1
            constrained_rhs[-1] = 0
        solution = np.linalg.solve(constrained, constrained_rhs)
        updated = solution > 0
        if np.array_equal(active, updated):
            break
        active = updated
    else:
        raise RuntimeError("Column active set did not converge")
    correction = (operator @ solution - rhs)[-1] if surface_active else 0.0
    return solution, correction, dict(iterations=iteration + 1, active=active, surface_active=surface_active,
                                      operator=constrained)


def column_tangent(diffusion, rates, rhs, ddiffusion, drates, drhs):
    solution, correction, info = damped_column(diffusion, rates, rhs)
    doperator = ddiffusion + np.diag(drates * info["active"])
    linear_rhs = drhs - doperator @ solution
    if info["surface_active"]:
        linear_rhs[-1] = 0
    tangent = np.linalg.solve(info["operator"], linear_rhs)
    return solution, correction, tangent, info


def limiting_rates(energy, stability, widths, *, c_eps=0.7, minimum=1e-8):
    """Extend buoyancy-limited damping continuously through zero old TKE."""
    length = np.sqrt(2 * np.maximum(energy, 0)) / np.sqrt(np.maximum(stability, 1e-12))
    for k in range(len(length) - 2, -1, -1):
        length[k] = min(length[k], length[k + 1] + widths[k + 1])
    length[-1] = min(length[-1], minimum + widths[-1])
    for k in range(1, len(length)):
        length[k] = min(length[k], length[k - 1] + widths[k])
    length = np.maximum(length, minimum)
    native = c_eps * np.sqrt(np.maximum(energy, 0)) / length
    buoyancy = c_eps * np.sqrt(np.maximum(stability, 1e-12)) / np.sqrt(2)
    return np.maximum(native, buoyancy)
