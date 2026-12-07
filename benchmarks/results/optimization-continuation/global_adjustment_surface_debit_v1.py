"""Research-only native allocation of a positive work charge with every wet cell bounded."""

import ast


def bounded_debit(power, energy, volume, dt):
    import jax.numpy as jnp
    from jax import lax

    stock = jnp.maximum(energy, 0)
    stock = jnp.where(volume > 0, stock, 0)
    capacity = jnp.sum(volume * stock) / dt
    admissible = (power > 0) & (power < capacity)
    gap = jnp.where(admissible, capacity - power, 1)
    upper = jnp.max(stock) / dt * power / gap
    active_volume = jnp.sum(jnp.where(stock > 0, volume, 0))
    initial = power / jnp.where(active_volume > 0, active_volume, 1)
    tolerance = 64 * jnp.finfo(energy.dtype).eps * power

    def weight(rate):
        denominator = stock + dt * rate
        return stock / jnp.where(denominator > 0, denominator, 1)

    def residual(rate):
        return rate * jnp.sum(volume * weight(rate)) - power

    def solve(_, guess):
        def condition(state):
            iteration, rate, defect = state
            return (iteration < 32) & (jnp.abs(defect) > tolerance) & admissible

        def advance(state):
            iteration, rate, defect = state
            slope = jnp.sum(volume * weight(rate) ** 2)
            rate = jnp.clip(rate - defect / jnp.where(slope > 0, slope, 1), 0, upper)
            return iteration + 1, rate, residual(rate)

        guess = jnp.minimum(guess, upper)
        _, rate, defect = lax.while_loop(condition, advance, (0, guess, residual(guess)))
        return jnp.where(admissible & (jnp.abs(defect) <= tolerance), rate, jnp.nan)

    rate = lax.custom_root(residual, initial, solve, lambda linear, rhs: rhs / linear(jnp.ones_like(rhs)))
    return rate * weight(rate)


def select_surface_work(power, energy, volume, dt, iteration, activation_iteration, archived):
    from jax import lax

    return lax.cond(
        (iteration >= activation_iteration) & (power > 0),
        lambda _: bounded_debit(power, energy, volume, dt),
        lambda _: archived(power, energy, volume, dt),
        operand=None,
    )


def add_surface_policy(body):
    conservation = next(
        node
        for node in body
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "settings.enable_conserve_energy and settings.enable_tke"
    )
    comparison = "work = redistribute(global_sum(fxa), available, volume, settings.dt_mom)"
    i = next(i for i, node in enumerate(conservation.body) if ast.unparse(node) == comparison)
    conservation.body[i : i + 1] = ast.parse("""
work = select_surface_work(global_sum(fxa), available, volume, settings.dt_mom, vs.itt, activation_iteration, redistribute)
""").body
