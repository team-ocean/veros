"""Component-local inventories for explicitly requested wet expansion."""

import numpy as np
import pytest

from wgrid_remapping_test import basin as basin, energy_remap as energy_remap  # noqa: F401

pytestmark = pytest.mark.usefixtures("jax_backend")


def three_basins():
    import jax.numpy as jnp
    from bathymetry_helpers import make_simulation
    from veros import veros_routine
    from veros.core.numerics import calc_initial_conditions_kernel

    bottom = np.ones((8, 10), dtype=int)
    bottom[2] = bottom[5] = 0
    simulation = make_simulation(bottom_indices=bottom, wind=0)

    @veros_routine(supports_compilation=True)
    def rebuild(state):
        pass

    simulation.rebuild_wet_forcing = rebuild
    with simulation.state.variables.unlock():
        vs = simulation.state.variables
        vs.temp = 10 * jnp.broadcast_to(vs.maskT[..., None], vs.temp.shape)
        vs.salt = 35 * jnp.broadcast_to(vs.maskT[..., None], vs.salt.shape)
        vs.update(calc_initial_conditions_kernel(simulation.state))
    prepared = simulation.prepare_integrator(record_diagnostics=())
    channel = jnp.zeros((8, 10), dtype=bool).at[2, 5].set(True)
    return prepared, prepared.pack(simulation.state), channel


def inventory(carry, name, grid, region):
    vs = carry.variables
    weight = np.asarray(getattr(vs, "area_" + grid.lower())[2:-2, 2:-2, None])
    weight = weight * np.asarray(vs.dzt) * np.asarray(getattr(vs, "hfac" + grid)[2:-2, 2:-2])
    weight = weight * region[..., None]
    value = np.asarray(getattr(vs, name)[2:-2, 2:-2])
    return np.sum(value * weight.reshape(weight.shape + (1,) * (value.ndim - 3)), axis=(0, 1, 2))


def test_component_pooling_preserves_histories_and_untouched_basin():
    import jax
    import jax.numpy as jnp

    prepared, initial, channel = three_basins()
    fields = {}
    names = [
        ("temp", "T"),
        ("salt", "T"),
        ("u", "U"),
        ("v", "V"),
        ("du", "U"),
        ("dv", "V"),
        ("dtemp", "T"),
        ("dsalt", "T"),
        ("dHd", "T"),
    ]
    for name, grid in names:
        if name not in initial.variables:
            continue
        value = getattr(initial.variables, name)
        x = jnp.arange(value.shape[0])[:, None, None, None] - 2
        basin_number = jnp.where(x < 2, 1, jnp.where(x < 5, 2, 3))
        history = jnp.arange(value.shape[-1])[None, None, None, :]
        seed = (
            8 + basin_number + 0.03 * history
            if name in ("temp", "salt")
            else 1e-4 * basin_number * (history + 1) * jnp.where(history % 2, -1, 1)
        )
        fields[name] = jnp.broadcast_to(seed, value.shape) * getattr(initial.variables, "mask" + grid)[..., None]
    initial = prepared.replace_variables(initial, **fields)
    target = jax.jit(
        lambda d: prepared.with_wet_geometry(initial, opening_m=d, channel=channel, redistribution="components")
    )(jnp.asarray(75.0))
    prepared.check_status(target)
    remote = np.broadcast_to(np.arange(8)[:, None] >= 6, (8, 10))
    merged = ~remote
    for name, grid in names:
        if name not in fields:
            continue
        for region in (remote, merged):
            np.testing.assert_allclose(
                inventory(target, name, grid, region),
                inventory(initial, name, grid, region),
                rtol=1e-12,
                atol=1e-3,
                err_msg=name,
            )
        np.testing.assert_array_equal(
            np.asarray(getattr(target.variables, name))[8:10, 2:12],
            np.asarray(getattr(initial.variables, name))[8:10, 2:12],
            err_msg=name,
        )
    default = prepared.with_wet_geometry(initial, opening_m=75.0, channel=channel)
    explicit = prepared.with_wet_geometry(initial, opening_m=75.0, channel=channel, redistribution="domain")
    for name in default.variables.fields():
        np.testing.assert_array_equal(getattr(default.variables, name), getattr(explicit.variables, name))
    np.testing.assert_allclose(
        inventory(default, "salt", "T", remote), inventory(initial, "salt", "T", remote) * 320 / 321, rtol=1e-12
    )


def test_component_pooling_has_analytic_geometry_products():
    import jax
    import jax.numpy as jnp

    prepared, initial, channel = three_basins()

    def objective(depth):
        result = prepared.with_wet_geometry(initial, opening_m=depth, channel=channel, redistribution="components")
        return result.variables.temp[4, 7, -1, result.variables.tau]

    point = jnp.asarray(75.0)
    expected = 10 * 16000 / (16000 + 75)
    derivative = -10 * 16000 / (16000 + 75) ** 2
    value, tangent = jax.jvp(objective, (point,), (jnp.asarray(1.0),))
    np.testing.assert_allclose(value, expected, rtol=1e-12)
    np.testing.assert_allclose(tangent, derivative, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(jax.grad(objective)(point), derivative, rtol=1e-10, atol=1e-12)
    for epsilon in (0.01, 0.001):
        np.testing.assert_allclose(
            (objective(point + epsilon) - objective(point - epsilon)) / (2 * epsilon), derivative, rtol=2e-3, atol=1e-8
        )


def test_component_pooling_rest_rebuilds_disconnected_pressure():
    prepared, initial, channel = three_basins()
    target = prepared.with_wet_geometry(initial, opening_m=75.0, channel=channel, redistribution="components")
    final = prepared.advance(target, n_steps=3, final_only=True)[0]
    prepared.check_status(final)
    for name in ("u", "v", "w"):
        np.testing.assert_allclose(getattr(final.variables, name), 0, atol=1e-12)


def test_component_pooling_rejects_a_new_isolated_pool():
    import jax
    import jax.numpy as jnp
    from bathymetry_helpers import make_simulation
    from veros import veros_routine

    simulation = make_simulation(bottom_indices=np.pad(np.ones((1, 1), dtype=int), ((0, 7), (0, 9))), wind=0)

    @veros_routine(supports_compilation=True)
    def rebuild(state):
        pass

    simulation.rebuild_wet_forcing = rebuild
    prepared = simulation.prepare_integrator(record_diagnostics=())
    initial = prepared.pack(simulation.state)
    channel = jnp.zeros((8, 10), dtype=bool).at[6, 6].set(True)
    result = jax.jit(
        lambda d: prepared.with_wet_geometry(initial, opening_m=d, channel=channel, redistribution="components")
    )(jnp.asarray(75.0))
    assert int(result.failure_code) == 6
    for name in ("temp", "salt", "u", "v", "kbot", "hfacT"):
        np.testing.assert_array_equal(getattr(result.variables, name), getattr(initial.variables, name))
    with pytest.raises(ValueError, match="redistribution"):
        prepared.with_wet_geometry(initial, opening_m=75.0, channel=channel, redistribution="other")


@pytest.mark.parametrize("cyclic", (False, True))
def test_single_component_pooling_agrees_with_domain(cyclic):
    from wet_geometry_test import channel_basin

    _, prepared, initial, channel = channel_basin(cyclic=cyclic)
    domain = prepared.with_wet_geometry(initial, opening_m=75.0, channel=channel)
    component = prepared.with_wet_geometry(initial, opening_m=75.0, channel=channel, redistribution="components")
    prepared.check_status(component)
    for name in domain.variables.fields():
        np.testing.assert_allclose(
            getattr(component.variables, name), getattr(domain.variables, name), rtol=1e-12, atol=1e-10, err_msg=name
        )


def test_component_opening_preserves_W_energy_and_work_histories(energy_remap):  # noqa: F811
    import jax.numpy as jnp
    from veros.core.geometry import connected_components
    from veros.remapping import remap_carry
    from veros.routines import tracing_context
    from wgrid_remapping_test import changed, inventory as W_inventory

    prepared, initial = energy_remap
    geometry = changed(prepared, initial, "opening", 0.2)
    with tracing_context():
        labels = connected_components(prepared._make_state(geometry.variables))
    labels = jnp.pad(labels, ((2, 2), (2, 2)), constant_values=labels.size)
    target = remap_carry(prepared, initial, geometry, redistribute=True, component_labels=labels)
    for name in ("tke", "eke", "dtke", "deke", "K_diss_v"):
        np.testing.assert_allclose(
            W_inventory(prepared, target, name, global_sum=True),
            W_inventory(prepared, initial, name, global_sum=True),
            rtol=2e-12,
            atol=1e-7,
        )
        values = np.asarray(getattr(target.variables, name))
        np.testing.assert_array_equal(values[~np.asarray(target.variables.maskW)], 0)
        if name in ("tke", "eke"):
            assert np.min(values) >= 0


@pytest.mark.parametrize("conserve_water", (False, True))
def test_component_pooling_trajectory_and_checkpoint_products(conserve_water):
    import jax
    import jax.numpy as jnp
    from veros.checkpointing import BinomialSchedule, CheckpointedIntegrator

    prepared, initial, channel = three_basins()
    pattern = jnp.sin(jnp.arange(8)[:, None] + jnp.arange(10)[None, :])
    initial = prepared.replace_variables(
        initial,
        temp=initial.variables.temp.at[2:-2, 2:-2].add(
            0.01 * pattern[..., None, None] * initial.variables.maskT[2:-2, 2:-2, :, None]
        ),
    )

    def control(depth):
        return prepared.with_wet_geometry(
            initial,
            opening_m=depth,
            channel=channel,
            redistribution="components",
            conserve=("temp", "salt", "momentum") + (("water",) if conserve_water else ()),
        )

    def terminal(carry):
        return jnp.sum(carry.variables.temp[2:-2, 2:-2, :, carry.variables.tau] * pattern[..., None])

    def advance(depth):
        return prepared.advance(control(depth), n_steps=2, final_only=True)[0]

    def objective(depth):
        return terminal(advance(depth))

    point = jnp.asarray(75.0)
    derivative = jax.grad(objective)(point)
    assert abs(float(derivative)) > 1e-8
    np.testing.assert_allclose(jax.jvp(objective, (point,), (jnp.asarray(1.0),))[1], derivative, rtol=1e-8, atol=1e-10)
    for epsilon in (0.01, 0.001):
        np.testing.assert_allclose(
            (objective(point + epsilon) - objective(point - epsilon)) / (2 * epsilon), derivative, rtol=2e-3, atol=1e-8
        )
    reverse = CheckpointedIntegrator(prepared, terminal_objective=terminal).value_and_grad(
        control(point), n_steps=2, schedule=BinomialSchedule(2, ram_checkpoints=1)
    )
    contraction = jax.vjp(control, point)[1](reverse.gradient)[0]
    np.testing.assert_allclose(contraction, derivative, rtol=1e-8, atol=1e-10)

    def remote(depth):
        return advance(depth).variables.temp[8:10, 2:12]

    np.testing.assert_allclose(jax.jvp(remote, (point,), (jnp.asarray(1.0),))[1], 0, atol=1e-12)
    opened, closed = advance(point), advance(jnp.asarray(0.0))
    prepared.check_status(opened)
    prepared.check_status(closed)
    for name in ("temp", "salt", "u", "v"):
        np.testing.assert_allclose(
            np.asarray(getattr(opened.variables, name))[8:10, 2:12],
            np.asarray(getattr(closed.variables, name))[8:10, 2:12],
            rtol=1e-10,
            atol=1e-10,
        )
