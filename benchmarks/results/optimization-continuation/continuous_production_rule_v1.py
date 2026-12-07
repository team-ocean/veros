"""Exact frozen-rate energy endpoint and mean under constant production."""


def linear_production(energy, production, loss_rate, dt):
    """Return the endpoint and time mean of E'=production-loss_rate*E.

    Inputs are nonnegative and may broadcast. The mean is in energy units, so
    neither zero incoming energy nor growing energy requires a capped multiplier.
    This research primitive does not define a native momentum/mixing scheme.
    """
    import jax.numpy as jnp

    q = loss_rate * dt
    small = jnp.abs(q) <= 1e-3
    safe = jnp.where(small, 1., q)
    phi_far = -jnp.expm1(-safe) / safe
    psi_far = (safe + jnp.expm1(-safe)) / (safe * safe)
    phi_small = 1 + q * (-1/2 + q * (1/6 + q * (-1/24 + q * (1/120 + q * (-1/720 + q/5040)))))
    psi_small = 1/2 + q * (-1/6 + q * (1/24 + q * (-1/120 + q * (1/720 + q * (-1/5040 + q/40320)))))
    phi = jnp.where(small, phi_small, phi_far)
    psi = jnp.where(small, psi_small, psi_far)
    return energy * jnp.exp(-q) + dt * production * phi, energy * phi + dt * production * psi
