"""Flux accuracy and derivative checks at empty donors and masked stencils."""

import numpy as np
import pytest


def flux_state():
    import jax.numpy as jnp
    from veros.state import get_default_state

    state = get_default_state()
    with state.settings.unlock():
        state.settings.update(nx=8, ny=10, nz=4, dt_tracer=10.0)
    state.initialize_variables()
    with state.variables.unlock():
        vs = state.variables
        vs.cost = 0.8 + 0.1 * jnp.cos(jnp.arange(vs.cost.size))
        vs.cosu = 0.8 + 0.1 * jnp.sin(jnp.arange(vs.cosu.size))
        vs.dxt = 100.0 + jnp.arange(vs.dxt.size)
        vs.dyt = 120.0 + jnp.arange(vs.dyt.size)
        vs.dzw = 30.0 + jnp.arange(vs.dzw.size)
    return state


def reference_flux(state, velocity, field, mask, axis):
    """Evaluate each stencil in extended precision using the centered flux law."""
    vs = state.variables
    shape = (state.settings.nx + (axis == 0), state.settings.ny + (axis == 1), state.settings.nz - (axis == 2))
    result = np.empty(shape)
    velocity, field, mask = (np.asarray(value, dtype=np.longdouble) for value in (velocity, field, mask))
    for output in np.ndindex(shape):
        center = [output[0] + (1 if axis == 0 else 2), output[1] + (1 if axis == 1 else 2), output[2]]

        def value(array, offset):
            coordinate = center.copy()
            coordinate[axis] = np.clip(coordinate[axis] + offset, 0, array.shape[axis] - 1)
            return array[tuple(coordinate)]

        left, right = value(field, 0), value(field, 1)
        jump = (right - left) * value(mask, 0)
        following = (value(field, 2) - right) * value(mask, 1)
        preceding = (left - value(field, -1)) * value(mask, -1)
        vel = value(velocity, 0)
        ratio = (preceding if vel > 0 else following) / (np.longdouble(1e-20) if abs(jump) < 1e-20 else jump)
        limiter = max(np.clip(2 * ratio, 0, 1), np.clip(ratio, 0, 2))
        if axis == 0:
            spacing = np.longdouble(vs.cost[center[1]]) * np.longdouble(vs.dxt[center[0]])
        elif axis == 1:
            spacing = np.longdouble(vs.cost[center[1]]) * np.longdouble(vs.dyt[center[1]])
            vel *= np.longdouble(vs.cosu[center[1]])
        else:
            spacing = np.longdouble(vs.dzw[center[2]])
        courant = abs(vel * state.settings.dt_tracer / spacing)
        result[output] = vel * (right + left) / 2 - abs(vel) * (1 - limiter + courant * limiter) * jump / 2
    return result


@pytest.mark.parametrize("axis", (0, 1, 2))
def test_superbee_flux_matches_extended_precision_and_resolved_products(axis):
    import jax
    import jax.numpy as jnp
    from veros.core.advection import _adv_superbee

    state = flux_state()
    rng = np.random.default_rng(172 + axis)
    shape = state.variables.maskT.shape
    field = jnp.asarray(rng.normal(size=shape))
    velocity = jnp.asarray(rng.choice((-1, 1), size=shape) * rng.uniform(0.2, 0.8, size=shape))
    mask = jnp.asarray(rng.integers(0, 2, size=shape))
    dx = (state.variables.dxt, state.variables.dyt, state.variables.dzw)[axis]

    def function(v, q):
        return _adv_superbee(state, v, q, mask, dx, axis)

    output = jax.jit(function)(velocity, field)
    expected = reference_flux(state, velocity, field, mask, axis)
    np.testing.assert_allclose(output, expected, rtol=2e-13, atol=2e-15)
    dv, dq = (jnp.asarray(rng.normal(size=shape)) for _ in range(2))
    tangent = jax.jvp(function, (velocity, field), (dv, dq))[1]
    seed = jnp.asarray(rng.normal(size=output.shape))
    vjp = jax.vjp(function, velocity, field)[1](seed)
    np.testing.assert_allclose(jnp.vdot(tangent, seed), jnp.vdot(vjp[0], dv) + jnp.vdot(vjp[1], dq), rtol=1e-12)
    for epsilon in (1e-6, 3e-7):
        difference = (
            function(velocity + epsilon * dv, field + epsilon * dq)
            - function(velocity - epsilon * dv, field - epsilon * dq)
        ) / (2 * epsilon)
        np.testing.assert_allclose(tangent, difference, rtol=1e-6, atol=2e-8)


@pytest.mark.parametrize("axis", (0, 1, 2))
@pytest.mark.parametrize("sign", (-1, 1))
def test_superbee_empty_donor_has_exactly_zero_flux(axis, sign):
    import jax
    import jax.numpy as jnp
    from veros.core.advection import _adv_superbee

    state = flux_state()
    shape = state.variables.maskT.shape
    coordinate = np.arange(shape[axis]).reshape(tuple(shape[axis] if i == axis else 1 for i in range(3)))
    contact = shape[axis] // 2
    field = jnp.asarray(
        np.broadcast_to(
            np.where(coordinate >= contact, -1e-4, 0) if sign > 0 else np.where(coordinate < contact, -1e-4, 0), shape
        )
    )
    rng = np.random.default_rng(90 + axis)
    velocity = jnp.asarray(sign * rng.uniform(1e-5, 1e-3, size=shape))
    dx = (state.variables.dxt, state.variables.dyt, state.variables.dzw)[axis]
    output = jax.jit(lambda v, q: _adv_superbee(state, v, q, jnp.ones(shape), dx, axis))(velocity, field)
    face = contact - (2 if axis < 2 else 1)
    np.testing.assert_array_equal(jnp.take(output, face, axis=axis), 0)
