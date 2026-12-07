"""Native residual-form CN increments with compensated carried endpoints."""
import jax
import jax.numpy as jnp
from veros.core.operators import solve_tridiagonal_jax


def increments(high, low, coefficient, h, d, dt):
    """Solve four carried fields using the native Veros tridiagonal primitive."""
    q = coefficient[:, :-1] / d[None, :-1]
    lower = -dt[:, None] / 2 * q / h[None, 1:]
    upper = -dt[:, None] / 2 * q / h[None, :-1]
    diagonal = jnp.ones_like(high).at[:, :-1].add(-upper).at[:, 1:].add(-lower)
    difference = (high[:, 1:] - high[:, :-1]) + (low[:, 1:] - low[:, :-1])
    flux = q * difference
    rhs = jnp.zeros_like(high).at[:, :-1].add(dt[:, None] * flux / h[None, :-1])
    rhs = rhs.at[:, 1:].add(-dt[:, None] * flux / h[None, 1:])
    zero = jnp.zeros((high.shape[0], 1), dtype=high.dtype)
    a = jnp.concatenate((zero, lower), axis=1)[:, None, :]
    b = diagonal[:, None, :]
    c = jnp.concatenate((upper, zero), axis=1)[:, None, :]
    mask = jnp.ones_like(b, dtype=bool)
    edge = jnp.zeros_like(mask).at[:, :, 0].set(True)
    delta = solve_tridiagonal_jax(a, b, c, rhs[:, None, :], mask, edge)[:, 0, :]
    endpoint_high = jax.lax.optimization_barrier(high + delta)
    rounded_delta = jax.lax.optimization_barrier(endpoint_high - high)
    endpoint_low = (high - (endpoint_high - rounded_delta)) + (delta - rounded_delta) + low
    return dict(delta=delta, high=endpoint_high, low=endpoint_low)
