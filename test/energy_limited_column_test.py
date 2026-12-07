"""Independent physical balances for the finite-reservoir column experiment."""

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def double_precision():
    import jax

    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def physical_energy(tracers, volumes, centers):
    values = np.asarray(tracers, dtype=np.longdouble)
    rho = np.longdouble(1024) * (1 - np.longdouble("0.0002") * values[:, 0] + np.longdouble("0.0008") * values[:, 1])
    return np.longdouble("9.81") * np.sum(rho * volumes * centers)


@pytest.mark.parametrize(
    "energy,background_energy", [(0.0, 0.0), (0.1, 0.0), (2.0, 0.0), (0.0, 0.2), (0.1, 0.03), (2.0, 2.0)]
)
def test_actual_flux_closes_both_reservoirs_and_matches_independent_implicit_solve(energy, background_energy):
    from scipy.optimize import brentq
    from benchmarks.ad_demos.energy_limited_column import step

    tracers = np.array([[5.0, 35.0], [7.0, 34.9]])
    volumes, centers = np.array([1.3, 0.8]), np.array([-1.5, -0.5])
    dt, area, rate, power, background_power = 2.0, 0.7, 0.3, 0.0, 0.0

    def ordinary(diffusivity):
        conductance = dt * area * diffusivity / np.diff(centers)[0]
        matrix = np.diag(volumes) + conductance * np.array([[1, -1], [-1, 1]])
        mixed = np.linalg.solve(matrix, volumes[:, None] * tracers)
        return mixed, float(physical_energy(mixed, volumes, centers) - physical_energy(tracers, volumes, centers))

    # Solve scalar constraints from independent physical PE differences rather
    # than the benchmark's rational inversion.
    background_nominal, turbulent_nominal = 0.04, 0.1
    background = background_nominal
    if ordinary(background)[1] > background_energy:
        background = (
            0.0
            if background_energy == 0
            else brentq(lambda value: ordinary(value)[1] - background_energy, 0, background_nominal, xtol=1e-13)
        )

    def turbulent_work(diffusivity):
        total = background + diffusivity
        return 0.0 if total == 0 else ordinary(total)[1] * diffusivity / total

    turbulent = turbulent_nominal
    if turbulent_work(turbulent) > energy:
        turbulent = (
            0.0
            if energy == 0
            else brentq(lambda value: turbulent_work(value) - energy, 0, turbulent_nominal, xtol=1e-13)
        )
    result = step(
        tracers,
        energy,
        background_energy,
        turbulent_diffusivity=turbulent_nominal,
        background_diffusivity=background_nominal,
        volumes=volumes,
        centers=centers,
        area=area,
        dt=dt,
        power=power,
        background_power=background_power,
        dissipation_rate=rate,
    )
    expected, gain = ordinary(background + turbulent)
    np.testing.assert_allclose(result["tracers"], expected, rtol=0, atol=2e-12)
    np.testing.assert_allclose(result["potential_gain"], gain, rtol=2e-9, atol=2e-11)
    np.testing.assert_allclose(
        np.sum(volumes[:, None] * result["tracers"], axis=0),
        np.sum(volumes[:, None] * tracers, axis=0),
        rtol=0,
        atol=2e-14,
    )
    assert float(result["energy"]) >= 0 and float(result["background_energy"]) >= 0
    assert float(result["dissipated"]) >= 0
    balance = float(result["energy"] + result["background_energy"] + result["dissipated"]) + gain
    np.testing.assert_allclose(balance, energy + background_energy, rtol=0, atol=2e-11)
    np.testing.assert_allclose(result["budget_residual"], 0, atol=2e-15)


def test_exhaustion_requires_coupling_the_tracer_flux_and_declaring_external_work():
    from benchmarks.ad_demos.energy_limited_column import mix_tracers, step

    tracers = np.array([[5.0, 35.0], [7.0, 34.9]])
    mixed, required_work = mix_tracers(tracers, 0.1, volumes=(1.0, 1.0), centers=(-1.5, -0.5))
    assert float(required_work) > 0.1
    # Sink-only capping and clipping the negative unconstrained update both
    # create this unaccounted PE gain when no source or energy is available.
    sink_only_energy = 0.0 - min(0.0, float(required_work))
    clipped_energy = max(0.0 - float(required_work), 0.0)
    for invalid_energy in (sink_only_energy, clipped_energy):
        assert invalid_energy + float(required_work) > 0.1
    exhausted = step(tracers, 0.0, 0.0, turbulent_diffusivity=0.1)
    np.testing.assert_array_equal(exhausted["tracers"], tracers)
    assert float(exhausted["potential_gain"]) == 0
    powered = step(tracers, 0.0, 0.0, turbulent_diffusivity=0.1, background_diffusivity=0.1, background_power=1.0)
    assert float(powered["turbulent_diffusivity"]) == 0
    np.testing.assert_allclose(powered["tracers"], mixed, atol=1e-14)
    assert float(powered["background_work"]) > 0
    np.testing.assert_allclose(powered["background_energy"] + powered["potential_gain"], 1.0, atol=1e-15)


def test_two_columns_conserve_donor_limited_exchange_and_repeated_mixing_with_sources():
    from benchmarks.ad_demos.energy_limited_column import exchange_energy, step

    energy = np.array([0.1, 0.2])
    for request, expected in ((0.3, [0, 0.3]), (-0.4, [0.3, 0]), (0.04, [0.06, 0.24])):
        changed = exchange_energy(energy, request)
        np.testing.assert_allclose(changed, expected, atol=1e-16)
        np.testing.assert_allclose(changed.sum(), energy.sum(), atol=1e-16)
        assert np.all(np.asarray(changed) >= 0)
    tracers = np.array([[[5.0, 35.0], [7.0, 34.9]], [[3.0, 35.2], [8.0, 34.8]]])
    background = np.array([0.05, 0.07])
    total = float(energy.sum() + background.sum())
    gains = 0.0
    heat = 0.0
    for _ in range(16):
        energy = np.array(exchange_energy(energy, 0.02), copy=True)
        updated = []
        for column in range(2):
            result = step(
                tracers[column],
                energy[column],
                background[column],
                turbulent_diffusivity=0.1,
                background_diffusivity=0.02,
                power=0.01,
                background_power=0.005,
                dissipation_rate=0.2,
            )
            gains += float(
                physical_energy(np.asarray(result["tracers"]), np.ones(2), np.array([-1.5, -0.5]))
                - physical_energy(tracers[column], np.ones(2), np.array([-1.5, -0.5]))
            )
            heat += float(result["dissipated"])
            energy[column], background[column] = float(result["energy"]), float(result["background_energy"])
            assert energy[column] >= 0 and background[column] >= 0
            updated.append(np.asarray(result["tracers"]))
        tracers = np.asarray(updated)
    np.testing.assert_allclose(
        energy.sum() + background.sum() + heat + gains, total + 16 * 2 * 0.015, rtol=0, atol=1e-10
    )


@pytest.mark.parametrize("energy,background_energy", [(2.0, 2.0), (0.1, 2.0), (2.0, 0.03), (0.1, 0.03)])
def test_products_and_resolved_differences_on_each_smooth_active_branch(energy, background_energy):
    import jax
    import jax.numpy as jnp
    from benchmarks.ad_demos.energy_limited_column import exchange_energy, step

    def function(z):
        result = step(
            jnp.array([[5.0, 35.0], [7.0, 34.9]]),
            energy * jnp.exp(z[0]),
            background_energy * jnp.exp(z[1]),
            turbulent_diffusivity=0.1 * jnp.exp(z[2]),
            background_diffusivity=0.04 * jnp.exp(z[3]),
            dissipation_rate=0.2,
        )
        return jnp.concatenate(
            (
                result["tracers"].ravel(),
                jnp.stack(
                    (result["energy"], result["background_energy"], result["potential_gain"], result["dissipated"])
                ),
            )
        )

    point, direction = jnp.zeros(4), jnp.array([0.2, -0.1, 0.3, -0.2])
    value, tangent = jax.jit(lambda z, v: jax.jvp(function, (z,), (v,)))(point, direction)
    seed = jnp.sin(jnp.arange(value.size) + 0.3)
    gradient = jax.jit(lambda z: jax.vjp(function, z)[1](seed)[0])(point)
    np.testing.assert_allclose(jnp.vdot(tangent, seed), jnp.vdot(gradient, direction), rtol=1e-11, atol=1e-13)
    assert np.linalg.norm(np.asarray(tangent)) > 1e-4
    for epsilon in (1e-3, 3e-4):
        difference = (function(point + epsilon * direction) - function(point - epsilon * direction)) / (2 * epsilon)
        np.testing.assert_allclose(difference, tangent, rtol=2e-3, atol=1e-8)
    for request in (0.04, 0.3, -0.4):
        transfer = lambda q: exchange_energy(jnp.array([0.1, 0.2]), q)
        tangent = jax.jvp(transfer, (jnp.asarray(request),), (jnp.asarray(1.0),))[1]
        gradient = jax.vjp(transfer, jnp.asarray(request))[1](jnp.array([0.2, 0.7]))[0]
        np.testing.assert_allclose(jnp.vdot(tangent, jnp.array([0.2, 0.7])), gradient, atol=1e-14)


def test_crossing_the_exhaustion_kink_uses_physical_finite_changes():
    from benchmarks.ad_demos.energy_limited_column import step

    tracers = np.array([[5.0, 35.0], [7.0, 34.9]])
    nominal = step(tracers, 2.0, 0.0, turbulent_diffusivity=0.1)
    threshold = float(nominal["potential_gain"])
    for energy in (0.9 * threshold, threshold, 1.1 * threshold):
        result = step(tracers, energy, 0.0, turbulent_diffusivity=0.1)
        assert float(result["energy"]) >= 0
        np.testing.assert_allclose(result["energy"] + result["potential_gain"], energy, atol=2e-15)
        np.testing.assert_allclose(result["potential_gain"], min(energy, threshold), rtol=1e-13)
    # A unique two-sided derivative is not claimed at the switching boundary.
