"""Experimental JAX kernels for the independently verified column equations."""

import jax
import jax.numpy as jnp

from veros import veros_kernel
from veros.core import utilities
from veros.core.operators import at, update


@veros_kernel
def redistribute(power, energy, volume, dt):
    positive = jnp.where(energy[..., :-1] > 0, energy[..., :-1], 0.0)
    interior_volume = volume[..., :-1]
    surface_volume = jnp.sum(volume[..., -1])

    def weight(rate):
        denominator = positive + dt * jnp.abs(rate)
        return positive / jnp.where(denominator > 0, denominator, 1.0)

    def equation(rate):
        return rate * (surface_volume + jnp.sum(interior_volume * weight(rate))) - power

    def solve(function, initial):
        magnitude = jnp.abs(power)
        sign = jnp.sign(power)
        upper = magnitude / surface_volume
        tolerance = 64 * jnp.finfo(energy.dtype).eps * magnitude

        def value_and_slope(rate):
            ratio = weight(rate)
            value = rate * (surface_volume + jnp.sum(interior_volume * ratio)) - magnitude
            slope = surface_volume + jnp.sum(interior_volume * ratio**2)
            return value, slope

        def condition(state):
            iteration, rate, residual = state
            return (iteration < 32) & (jnp.abs(residual) > tolerance)

        def iteration(state):
            count, rate, residual = state
            _, slope = value_and_slope(rate)
            rate = jnp.clip(rate - residual / slope, 0, upper)
            residual, _ = value_and_slope(rate)
            return count + 1, rate, residual

        guess = jnp.abs(initial)
        residual, _ = value_and_slope(guess)
        _, magnitude_rate, residual = jax.lax.while_loop(condition, iteration, (0, guess, residual))
        return jnp.where(jnp.abs(residual) <= tolerance, sign * magnitude_rate, jnp.nan)

    initial = power / (surface_volume + jnp.sum(interior_volume * (positive > 0)))
    rate = jax.lax.custom_root(equation, initial, solve, lambda linear, rhs: rhs / linear(jnp.ones_like(rhs)))
    work = jnp.zeros_like(energy)
    work = update(work, at[..., :-1], rate * weight(rate))
    return update(work, at[..., -1], rate)


def _surface(a, b, c, d, water, edge, b_edge):
    original = utilities.solve_implicit(a, b, c, d, water, b_edge=b_edge, edge_mask=edge)
    active = (original[..., -1] < 0) & water[..., -1]
    constrained_a = update(a, at[..., -1], jnp.where(active, 0.0, a[..., -1]))
    constrained_b = update(b, at[..., -1], jnp.where(active, 1.0, b[..., -1]))
    constrained_d = update(d, at[..., -1], jnp.where(active, 0.0, d[..., -1]))
    constrained_edge = update(b_edge, at[..., -1], jnp.where(active, 1.0, b_edge[..., -1]))
    solution = utilities.solve_implicit(
        constrained_a, constrained_b, c, constrained_d, water, b_edge=constrained_edge, edge_mask=edge
    )
    lower = jnp.where(edge[..., -1], 0.0, a[..., -1])
    diagonal = jnp.where(edge[..., -1], b_edge[..., -1], b[..., -1])
    correction = jnp.where(active, lower * solution[..., -2] + diagonal * solution[..., -1] - d[..., -1], 0.0)
    return solution, correction


@veros_kernel
def damped_column(a, b, c, d, water, edge, b_edge, rates):
    # The policy chooses the exact piecewise-linear equation. Its derivative is
    # supplied by the final solve with the original coefficients and fixed policy.
    frozen = jax.tree.map(jax.lax.stop_gradient, (a, b, c, d, water, edge, b_edge, rates))

    def policy_solve(active, arguments):
        aa, bb, cc, dd, wet, bottom, edge_b, rr = arguments
        return _surface(aa, bb + rr * active, cc, dd, wet, bottom, edge_b + rr * active)

    def condition(state):
        count, active, changed = state
        return (count < d.shape[-1] + 2) & changed

    def iteration(state):
        count, active, changed = state
        value, _ = policy_solve(active, frozen)
        next_active = (value > 0) & water
        return count + 1, next_active, jnp.any(next_active != active)

    _, active, changed = jax.lax.while_loop(condition, iteration, (0, water, jnp.bool_(True)))
    solution, correction = policy_solve(active, (a, b, c, d, water, edge, b_edge, rates))
    consistent = ~changed & jnp.all(((solution > 0) & water) == active)
    return jnp.where(consistent, solution, jnp.nan), correction
