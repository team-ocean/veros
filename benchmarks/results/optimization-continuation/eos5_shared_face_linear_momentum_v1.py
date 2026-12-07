"""Residual form of implicit vertical momentum diffusion for the retained faces."""
import jax.numpy as jnp

from veros.core.operators import solve_tridiagonal_jax


def face_increment_and_power(velocity, h, d, viscosity, duration):
    conductance = viscosity / d
    lower = -duration * conductance / h[1:]
    upper = -duration * conductance / h[:-1]
    diagonal = jnp.ones_like(velocity).at[:-1].add(-upper).at[1:].add(-lower)
    difference = jnp.diff(velocity)
    flux = duration * conductance * difference
    rhs = jnp.zeros_like(diagonal).at[:-1].add(flux / h[:-1]).at[1:].add(-flux / h[1:])
    zero = jnp.zeros(1, dtype=velocity.dtype)
    a = jnp.concatenate((zero, lower))[None, None, :]
    c = jnp.concatenate((upper, zero))[None, None, :]
    water = jnp.ones_like(a, dtype=bool)
    edge = jnp.zeros_like(water).at[..., 0].set(True)
    increment = solve_tridiagonal_jax(a, diagonal[None,None,:], c, rhs[None,None,:], water, edge)[0,0]
    before = difference / d
    after = before + jnp.diff(increment) / d
    return increment, viscosity * after * (before + after) / 2


def allocate_face_power(viscosities, faces, duration, column_sizes):
    rates = [jnp.zeros(size, dtype=jnp.float64) for size in column_sizes]
    increments = []
    for face in faces:
        side_viscosities = []
        n = len(face["d"])
        for side in face["sides"]:
            if side["column"] is None:
                side_viscosities.append(side["viscosity"])
            else:
                k = side["offset"]
                side_viscosities.append(viscosities[side["column"]][k:k+n])
        viscosity = (side_viscosities[0] + side_viscosities[1]) / 2
        increment, power = face_increment_and_power(face["u"],face["h"],face["d"],viscosity,duration)
        increments.append(increment)
        for owner in face["owners"]:
            column,k,weight=owner["column"],owner["offset"],owner["weight"]
            rates[column] = rates[column].at[k:k+n].add(weight*power)
    return tuple(rates), tuple(increments)
