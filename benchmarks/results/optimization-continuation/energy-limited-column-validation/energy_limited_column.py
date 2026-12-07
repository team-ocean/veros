"""Finite-reservoir mixing prerequisite with a linear equation of state.

This two-layer experiment changes the actual shared heat/salt diffusivity when
mixing work exhausts TKE or a finite background-work reservoir. It does not
modify native ocean physics or certify a turbulence closure for global use.
"""


def density(tracers):
    """Density in kg/m³ for cell-mean temperature and salinity."""
    return 1024.0 * (1 - 2e-4 * tracers[..., 0] + 8e-4 * tracers[..., 1])


def potential_energy(tracers, volumes, centers):
    """Gravitational potential energy in joules at fixed cell centroids."""
    import jax.numpy as jnp

    return 9.81 * jnp.sum(density(tracers) * volumes * centers)


def _mixing_coefficients(tracers, volumes, centers, area, dt):
    import jax.numpy as jnp

    contrast = density(tracers)[0] - density(tracers)[1]
    distance = centers[1] - centers[0]
    alpha = dt * area / distance * jnp.sum(1 / volumes)
    coefficient = dt * 9.81 * area * contrast
    return alpha, coefficient


def mix_tracers(tracers, diffusivity, *, volumes, centers, area=1.0, dt=1.0):
    """Backward-Euler conservative mixing with one heat/salt diffusivity.

    Layers are ordered bottom to top. Geometry and coefficients stay frozen
    during this step. The supplied initial density contrast must be nonnegative.
    """
    import jax.numpy as jnp

    volumes, centers = jnp.asarray(volumes), jnp.asarray(centers)
    alpha, coefficient = _mixing_coefficients(tracers, volumes, centers, area, dt)
    difference = (tracers[1] - tracers[0]) / (1 + alpha * diffusivity)
    transfer = dt * area * diffusivity * difference / (centers[1] - centers[0])
    change = jnp.stack((transfer / volumes[0], -transfer / volumes[1]))
    return tracers + change, coefficient * diffusivity / (1 + alpha * diffusivity)


def _limit(nominal, budget, coefficient, alpha, offset):
    import jax.numpy as jnp

    demand = coefficient * nominal / (offset + alpha * nominal)
    active = budget < demand
    denominator = jnp.where(coefficient > alpha * budget, coefficient - alpha * budget, 1.0)
    allowed = budget * offset / denominator
    return jnp.where(active, allowed, nominal), active


def step(
    tracers,
    energy,
    background_energy,
    *,
    turbulent_diffusivity,
    background_diffusivity=0.0,
    volumes=(1.0, 1.0),
    centers=(-1.5, -0.5),
    area=1.0,
    dt=1.0,
    power=0.0,
    background_power=0.0,
    dissipation_rate=0.0,
):
    """Spend finite energy on actual mixing, then dissipate remaining TKE.

    Energies are joules, powers are watts and diffusivities are m²/s. Inputs
    require nonnegative reservoirs, powers, diffusivities and damping, positive
    volumes/area/timestep, ascending centroids and stable initial density.
    Source power is deposited before mixing. Background mixing is limited first
    against its separate reservoir; turbulent mixing uses remaining TKE. Both
    tracer fluxes use their common backward-Euler endpoint gradient. Dissipation
    is implicit, E_new = E_remaining / (1 + dt * rate), and heats a recorded
    reservoir. Active constraints set the mathematical exhausted state to zero.
    No negative-energy update is clipped after an unconstrained tracer step.
    """
    import jax.numpy as jnp

    tracers = jnp.asarray(tracers)
    volumes, centers = jnp.asarray(volumes), jnp.asarray(centers)
    alpha, coefficient = _mixing_coefficients(tracers, volumes, centers, area, dt)
    available = energy + dt * power
    background_available = background_energy + dt * background_power
    background, background_active = _limit(background_diffusivity, background_available, coefficient, alpha, 1.0)
    turbulent, turbulent_active = _limit(turbulent_diffusivity, available, coefficient, alpha, 1 + alpha * background)
    diffusivity = background + turbulent
    mixed, gain = mix_tracers(tracers, diffusivity, volumes=volumes, centers=centers, area=area, dt=dt)
    denominator = 1 + alpha * diffusivity
    background_work = coefficient * background / denominator
    turbulent_work = coefficient * turbulent / denominator
    remaining = jnp.where(turbulent_active, 0.0, available - turbulent_work)
    energy_new = remaining / (1 + dt * dissipation_rate)
    # On the background-limited branch, this nonnegative expression avoids
    # subtraction at the exact exhausted-reservoir boundary.
    background_new = jnp.where(
        background_active,
        background_available * alpha * turbulent / denominator,
        background_available - background_work,
    )
    dissipated = dt * dissipation_rate * energy_new
    residual = energy_new + background_new + gain + dissipated - energy - background_energy
    residual -= dt * (power + background_power)
    return dict(
        tracers=mixed,
        energy=energy_new,
        background_energy=background_new,
        dissipated=dissipated,
        potential_gain=gain,
        turbulent_work=turbulent_work,
        background_work=background_work,
        turbulent_diffusivity=turbulent,
        background_diffusivity=background,
        turbulent_limited=turbulent_active,
        background_limited=background_active,
        budget_residual=residual,
    )


def exchange_energy(energies, requested_transfer):
    """Transfer joules from column zero to one, bounded by the donor energy."""
    import jax.numpy as jnp

    amount = jnp.where(
        requested_transfer >= 0,
        jnp.minimum(requested_transfer, energies[0]),
        -jnp.minimum(-requested_transfer, energies[1]),
    )
    return energies + jnp.stack((-amount, amount))


def run():
    """Measure exhausted, feasible, externally powered and transported cases."""
    import hashlib
    import os
    from pathlib import Path
    import time

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    import jax.numpy as jnp
    import numpy as np

    jax.config.update("jax_enable_x64", True)
    started = time.perf_counter()
    initial = jnp.array([[5.0, 35.0], [7.0, 34.9]])
    rows = []
    for label, energy, background_energy, options in (
        ("exhausted", 0.0, 0.0, {}),
        ("limited", 0.1, 0.0, {}),
        ("feasible", 2.0, 0.0, {}),
        ("background", 0.0, 0.2, dict(background_diffusivity=0.1)),
        (
            "source_and_dissipation",
            0.0,
            0.0,
            dict(power=0.2, background_power=0.1, background_diffusivity=0.05, dissipation_rate=0.3),
        ),
    ):
        result = step(initial, energy, background_energy, turbulent_diffusivity=0.1, **options)
        row = {key: np.asarray(value).tolist() for key, value in result.items()}
        row["label"] = label
        rows.append(row)
    transported = exchange_energy(jnp.array([0.1, 0.2]), jnp.asarray(0.15))
    source = Path(__file__).resolve()
    return dict(
        status="measured",
        producer=dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
        cases=rows,
        transported_energy=np.asarray(transported).tolist(),
        new_ocean_steps=0,
        production_change_adopted=False,
        seconds=time.perf_counter() - started,
        scope="Two-layer linear-EOS finite-reservoir prerequisite. No native turbulence or global-ocean adoption.",
    )


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2))
