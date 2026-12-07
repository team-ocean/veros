"""Verify proposed column equations before any modified ocean trajectory."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np
from scipy.optimize import minimize

from consistent_tke_column_reference import redistribute, damped_column, column_tangent, limiting_rates

root = Path(__file__).resolve().parent
output = root / "consistent-tke-reference-verification.json"
assert not output.exists()
started = time.perf_counter()
rng = np.random.default_rng(983)
energy = rng.uniform(-1e-6, 1e-6, size=(4, 5, 15))
energy[0, 0, :-1] = 0
volume = rng.uniform(0.1, 1, size=energy.shape)
volume[..., -1] *= 0.5
direction = rng.uniform(-1e-7, 1e-7, size=energy.shape)
direction[0, 0, :-1] = 0
dt = 1800.0
allocation = []
for power in (-1e-9, 0, 1e-9):
    dpower = 1e-11
    work, rate, tangent, drate = redistribute(power, energy, volume, dt,
                                             power_tangent=dpower, energy_tangent=direction)
    residual = abs(np.sum(volume * work) - power)
    derivative_residual = abs(np.sum(volume * tangent) - dpower)
    assert residual < 1e-21 and derivative_residual < 1e-23
    if power > 0:
        assert np.max(dt * work[..., :-1] - np.maximum(energy[..., :-1], 0)) <= 1e-22
    np.testing.assert_array_equal(work[0, 0, :-1], np.zeros(14))
    for epsilon in (1e-3, 1e-4):
        plus = redistribute(power + epsilon * dpower, energy + epsilon * direction, volume, dt)[0]
        minus = redistribute(power - epsilon * dpower, energy - epsilon * direction, volume, dt)[0]
        np.testing.assert_allclose(tangent, (plus - minus) / (2 * epsilon), rtol=2e-5, atol=1e-17)
    allocation.append(dict(power=power, rate=rate, integrated_residual=float(residual),
                           derivative_residual=float(derivative_residual)))

columns = []
for index in range(48):
    size = 1 + index % 15
    widths = rng.uniform(0.5, 2, size=size)
    conductance = rng.uniform(0.01, 1, size=size - 1)
    diffusion = np.eye(size)
    for k, coefficient in enumerate(conductance):
        diffusion[k, k] += coefficient / widths[k]
        diffusion[k, k + 1] = -coefficient / widths[k]
        diffusion[k + 1, k + 1] += coefficient / widths[k + 1]
        diffusion[k + 1, k] = -coefficient / widths[k + 1]
    rates = rng.uniform(0, 4, size=size)
    rhs = rng.uniform(-1, 1, size=size)
    if index == 0:
        rhs[:] = -1
    solution, correction, info = damped_column(diffusion, rates, rhs)
    residual = diffusion @ solution + rates * np.maximum(solution, 0) - rhs
    np.testing.assert_allclose(residual[:-1], 0, atol=1e-12)
    np.testing.assert_allclose(residual[-1], correction, atol=1e-12)
    assert solution[-1] >= 0 and correction >= -1e-12
    assert abs(solution[-1] * correction) < 1e-12
    assert np.min(rates * np.maximum(solution, 0)) >= 0
    energy_residual = abs(np.sum(widths * ((1 + rates * info["active"]) * solution - rhs)) - widths[-1] * correction)
    assert energy_residual < 1e-11

    # An independent convex minimization supplies the oracle for the active set.
    def value(x):
        return (0.5 * np.vdot(x * widths, diffusion @ x)
                + 0.5 * np.sum(widths * rates * np.maximum(x, 0)**2) - np.vdot(widths * rhs, x))

    def gradient(x):
        return widths * (diffusion @ x + rates * np.maximum(x, 0) - rhs)

    oracle = minimize(value, np.zeros(size), jac=gradient, method="SLSQP",
                      bounds=[(None, None)] * (size - 1) + [(0, None)],
                      options=dict(ftol=1e-13, maxiter=300))
    assert oracle.success, oracle.message
    oracle_error = float(np.max(abs(oracle.x - solution)))
    assert oracle_error < 2e-6
    drates = rng.uniform(-0.1, 0.1, size=size)
    drhs = rng.uniform(-0.1, 0.1, size=size)
    _, _, tangent, _ = column_tangent(diffusion, rates, rhs, np.zeros_like(diffusion), drates, drhs)
    for epsilon in (1e-4, 1e-5):
        plus = damped_column(diffusion, rates + epsilon * drates, rhs + epsilon * drhs)[0]
        minus = damped_column(diffusion, rates - epsilon * drates, rhs - epsilon * drhs)[0]
        np.testing.assert_allclose(tangent, (plus - minus) / (2 * epsilon), rtol=1e-7, atol=1e-9)
    columns.append(dict(levels=size, iterations=info["iterations"], energy_residual=float(energy_residual),
                        independent_convex_oracle_error=oracle_error))

# The old own-buoyancy rate turns on across an extremely small energy interval.
# The extension agrees with its positive branch and remains bounded at zero.
stability = np.full(15, 5e-9)
widths = np.full(15, 100.0)
limiting = []
for value in (-1e-8, -1e-20, 0, 1e-25, 1e-20, 1e-8):
    rates = limiting_rates(np.full(15, value), stability, widths)
    np.testing.assert_allclose(rates, 0.7 * np.sqrt(stability) / np.sqrt(2), rtol=1e-13)
    limiting.append(dict(energy=value, rate=float(rates[5])))

report = dict(
    status="passed",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    helper=dict(path=str(root / "consistent_tke_column_reference.py"),
                sha256=hashlib.sha256((root / "consistent_tke_column_reference.py").read_bytes()).hexdigest()),
    allocation=allocation,
    columns=columns,
    limiting_rates=limiting,
    new_ocean_evaluations=0,
    adopted=False,
    scope="Independent NumPy/SciPy reference equations and derivatives for a proposed change to TKE "
    "damping and numerical-work redistribution. Native kernel, saved-column and trajectory integration "
    "remain unverified. No M1 acceptance or full energy-positivity claim.",
    seconds=time.perf_counter() - started,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(status=report["status"], columns=len(columns), max_iterations=max(x["iterations"] for x in columns),
                     max_oracle_error=max(x["independent_convex_oracle_error"] for x in columns), seconds=report["seconds"])))
