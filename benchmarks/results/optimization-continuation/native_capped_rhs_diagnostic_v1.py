"""Bounded device-native DOP853moments for a frozen capped energy interval."""
from pathlib import Path
import json
import jax
import jax.numpy as jnp
from veros.core.operators import safe_sqrt
COEFFICIENTS = json.loads(Path(__file__).with_name('capped-dop853-coefficients-v1.json').read_text())

def rhs_program(energy, production, transport, nmid, limits, parameters, dt, *, max_trials=512):
    shape = energy.shape
    count = energy.size
    dtype = energy.dtype
    ck, ce, floor, kmax, positive_policy = parameters
    work_n = nmid.at[..., -1].set(0.0)
    gamma = ce * safe_sqrt(nmid / 2)
    a = jnp.asarray(COEFFICIENTS['A'], dtype=dtype)
    b = jnp.asarray(COEFFICIENTS['B'], dtype=dtype)
    e3 = jnp.asarray(COEFFICIENTS['E3'], dtype=dtype)
    e5 = jnp.asarray(COEFFICIENTS['E5'], dtype=dtype)
    maximum_step = dt / 32
    rtol = jnp.asarray(1e-13, dtype)
    atol = jnp.asarray(1e-17, dtype)

    def rhs(y):
        current = y[:count].reshape(shape)
        root = safe_sqrt(current)
        length = jnp.maximum(floor, jnp.minimum(safe_sqrt(2 * current / nmid), limits))
        viscosity = jnp.minimum(kmax, ck * length * root)
        damping = ce * root / length
        damping = jnp.where(positive_policy > 0.5, jnp.maximum(damping, gamma), damping)
        heat = damping * current
        change = (transport @ current.reshape(count)).reshape(shape) + production - viscosity * work_n - heat
        return jnp.concatenate((change.reshape(count), current.reshape(count), viscosity.reshape(count), heat.reshape(count)))
    initial = jnp.concatenate((energy.reshape(count), jnp.zeros(3 * count, dtype=dtype)))
    return rhs(initial)
