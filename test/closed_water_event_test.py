"""Native linear-free-surface water accounting for explicit geometry events."""

import numpy as np
import pytest

from component_pooling_test import three_basins

pytestmark = pytest.mark.usefixtures("jax_backend")
CONSERVE = ("temp", "salt", "momentum", "water")


def water_storage(carry, gravity, region):
    vs = carry.variables
    area = np.asarray(vs.area_t[2:-2, 2:-2]) * region
    nominal = np.sum(area[..., None] * np.asarray(vs.hfacT[2:-2, 2:-2]) * np.asarray(vs.dzt))
    free = np.sum(
        area[..., None] * np.asarray(vs.maskT[2:-2, 2:-2, -1, None]) * np.asarray(vs.psi[2:-2, 2:-2]) / gravity,
        axis=(0, 1),
    )
    return nominal + free


def seed_surface(prepared, initial, levels):
    import jax.numpy as jnp

    gravity = prepared._template.settings.grav
    pressure = initial.variables.maskT[..., -1, None] * gravity * jnp.asarray(levels)[None, None, :]
    return prepared.replace_variables(initial, psi=pressure, ssh=pressure[..., initial.variables.tau] / gravity)


def test_closed_water_preserves_all_histories_and_existing_inventories():
    import jax
    import jax.numpy as jnp

    prepared, initial, channel = three_basins()
    initial = seed_surface(prepared, initial, (0.2, -0.1, 0.4))
    gravity = prepared._template.settings.grav
    closed = jax.jit(
        lambda d: prepared.with_wet_geometry(
            initial, opening_m=d, channel=channel, redistribution="components", conserve=CONSERVE
        )
    )(jnp.asarray(75.0))
    ordinary = prepared.with_wet_geometry(initial, opening_m=75.0, channel=channel, redistribution="components")
    prepared.check_status(closed)
    remote = np.broadcast_to(np.arange(8)[:, None] >= 6, (8, 10))
    for region in (remote, ~remote):
        np.testing.assert_allclose(
            water_storage(closed, gravity, region), water_storage(initial, gravity, region), rtol=1e-12, atol=1e-3
        )
    expected = (40 * np.array([0.2, -0.1, 0.4]) - 75) / 41
    np.testing.assert_allclose(np.asarray(closed.variables.psi[4, 7]) / gravity, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(closed.variables.psi[8:10, 2:12], initial.variables.psi[8:10, 2:12])
    np.testing.assert_array_equal(closed.variables.ssh[8:10, 2:12], initial.variables.ssh[8:10, 2:12])
    np.testing.assert_allclose(
        closed.variables.ssh, closed.variables.psi[..., closed.variables.tau] / gravity, rtol=0, atol=1e-14
    )
    for name in ordinary.variables.fields():
        if name not in ("psi", "ssh"):
            np.testing.assert_array_equal(
                getattr(closed.variables, name), getattr(ordinary.variables, name), err_msg=name
            )


def test_closed_water_has_analytic_products_at_fixed_topology():
    import jax
    import jax.numpy as jnp

    prepared, initial, channel = three_basins()
    initial = seed_surface(prepared, initial, (0.25, 0.25, 0.25))
    gravity = prepared._template.settings.grav

    def response(depth):
        result = prepared.with_wet_geometry(
            initial, opening_m=depth, channel=channel, redistribution="components", conserve=CONSERVE
        )
        vs = result.variables
        area = vs.area_t[2:-2, 2:-2]
        nominal = jnp.sum(area[..., None] * vs.hfacT[2:-2, 2:-2] * vs.dzt)
        storage = nominal + jnp.sum(area * vs.maskT[2:-2, 2:-2, -1] * vs.psi[2:-2, 2:-2, vs.tau] / gravity)
        return jnp.array((vs.psi[4, 7, vs.tau] / gravity, vs.temp[4, 7, -1, vs.tau], storage / 1e13))

    point = jnp.asarray(75.0)
    value, tangent = jax.jvp(response, (point,), (jnp.asarray(1.0),))
    expected = np.array((-1 / 41, -10 * 16000 / (16000 + 75) ** 2, 0))
    np.testing.assert_allclose(value[0], (10 - 75) / 41, rtol=1e-12)
    np.testing.assert_allclose(tangent, expected, rtol=1e-10, atol=1e-12)
    seed = jnp.asarray((1.0, 0.7, 1.3))
    np.testing.assert_allclose(jax.vjp(response, point)[1](seed)[0], np.dot(expected, seed), rtol=1e-10, atol=1e-12)
    for epsilon in (0.01, 0.001):
        np.testing.assert_allclose(
            (response(point + epsilon) - response(point - epsilon)) / (2 * epsilon), expected, rtol=2e-3, atol=1e-8
        )


def test_closed_water_rest_and_native_storage_remain_balanced():
    prepared, initial, channel = three_basins()
    initial = seed_surface(prepared, initial, (0.25, 0.25, 0.25))
    gravity = prepared._template.settings.grav
    target = prepared.with_wet_geometry(
        initial, opening_m=75.0, channel=channel, redistribution="components", conserve=CONSERVE
    )
    remote = np.broadcast_to(np.arange(8)[:, None] >= 6, (8, 10))
    for _ in range(3):
        target, _ = prepared.step(target)
        prepared.check_status(target)
        for region in (remote, ~remote):
            np.testing.assert_allclose(
                water_storage(target, gravity, region), water_storage(initial, gravity, region), rtol=1e-12, atol=1e-3
            )
        for name in ("u", "v", "w"):
            np.testing.assert_allclose(getattr(target.variables, name), 0, atol=1e-12)


def test_closed_water_requires_supported_conventions_and_wet_surface():
    import jax
    import jax.numpy as jnp
    from bathymetry_helpers import make_simulation
    from veros import veros_routine

    prepared, initial, channel = three_basins()
    with pytest.raises(ValueError, match="component redistribution"):
        prepared.with_wet_geometry(initial, opening_m=75.0, channel=channel, conserve=CONSERVE)
    simulation = make_simulation(bottom_indices=np.pad(np.ones((1, 1), dtype=int), ((0, 7), (0, 9))), wind=0)

    @veros_routine(supports_compilation=True)
    def rebuild(state):
        pass

    simulation.rebuild_wet_forcing = rebuild
    prepared = simulation.prepare_integrator(record_diagnostics=())
    initial = prepared.pack(simulation.state)
    channel = jnp.zeros((8, 10), dtype=bool).at[1:4, 0].set(True)
    rejected = jax.jit(
        lambda d: prepared.with_wet_geometry(
            initial, opening_m=d, channel=channel, redistribution="components", conserve=CONSERVE
        )
    )(jnp.asarray(400.0))
    assert int(rejected.failure_code) == 6
    for name in initial.variables.fields():
        np.testing.assert_array_equal(getattr(rejected.variables, name), getattr(initial.variables, name), err_msg=name)
