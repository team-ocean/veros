"""Momentum work against native W-grid friction diagnostics."""

from copy import copy

import numpy as np
import pytest


CASES = (
    ("rayleigh_friction", "K_diss_bot", False),
    ("linear_bottom_friction", "K_diss_bot", False),
    ("quadratic_bottom_friction", "K_diss_bot", False),
    ("explicit_vert_friction", "K_diss_v", False),
    ("implicit_vert_friction", "K_diss_v", False),
    ("harmonic_friction", "K_diss_h", False),
    ("harmonic_friction", "K_diss_h", True),
)


def friction_state(partial, noslip):
    import jax.numpy as jnp
    from bathymetry_helpers import make_simulation
    from veros import runtime_settings

    object.__setattr__(runtime_settings, "diskless_mode", True)
    object.__setattr__(runtime_settings, "linear_solver", "scipy_jax")
    bottom = np.tile(np.array([0, 1, 2, 3, 4]), (8, 2))
    simulation = make_simulation(partial_cells=partial, bottom_indices=bottom, wind=0)
    prepared = simulation.prepare_integrator(record_diagnostics=())
    carry = prepared.pack(simulation.state)
    if partial:
        depths = carry.variables.ht[2:-2, 2:-2]
        pattern = jnp.cos(jnp.arange(depths.size).reshape(depths.shape))
        carry = prepared.with_bathymetry(carry, jnp.where(depths > 0, depths - 30 - 10 * pattern, 0))
        prepared.check_status(carry)
    state = prepared._make_state(carry.variables)
    state._settings = copy(state.settings)
    with state.settings.unlock():
        state.settings.enable_conserve_energy = True
        state.settings.enable_noslip_lateral = noslip
        state.settings.enable_hor_friction_cos_scaling = True
        state.settings.A_h = 100
        state.settings.r_ray = 1e-5
        state.settings.r_bot = 2e-5
        state.settings.r_quad_bot = 1e-3
    rng = np.random.default_rng(68)
    with state.variables.unlock():
        vs = state.variables
        vs.cost = jnp.linspace(.8, 1, vs.cost.size)
        vs.cosu = jnp.linspace(.81, 1.01, vs.cosu.size)
        vs.area_t = vs.dxt[:, None] * vs.dyt[None, :] * vs.cost[None, :]
        vs.area_u = vs.dxu[:, None] * vs.dyt[None, :] * vs.cost[None, :]
        vs.area_v = vs.dxt[:, None] * vs.dyu[None, :] * vs.cosu[None, :]
        for name, mask in (("u", vs.maskU), ("v", vs.maskV)):
            field = 0.01 * jnp.asarray(rng.normal(size=mask.shape)) * mask
            setattr(vs, name, jnp.broadcast_to(field[..., None], getattr(vs, name).shape))
        vs.kappaM = jnp.full_like(vs.kappaM, 1e-3)
    return state


@pytest.mark.parametrize("partial", (False, True))
@pytest.mark.parametrize("kernel,diagnostic,noslip", CASES)
def test_friction_work_matches_energy_diagnostic(partial, kernel, diagnostic, noslip):
    import jax.numpy as jnp
    from veros.core import friction
    from veros.routines import tracing_context

    state = friction_state(partial, noslip)
    vs = state.variables
    with tracing_context():
        result = getattr(friction, kernel)(state)
    work = jnp.asarray(0.0)
    for name, grid, tendency in (("u", "U", result.du_mix), ("v", "V", result.dv_mix)):
        fraction = getattr(vs, "hfac" + grid) if partial else getattr(vs, "mask" + grid)
        volume = getattr(vs, "area_" + grid.lower())[..., None] * vs.dzt * fraction
        work -= jnp.sum((getattr(vs, name)[..., vs.tau] * tendency * volume)[2:-2, 2:-2])
    weights = (vs.area_t[..., None] * vs.dzw * vs.maskW).at[:, :, -1].multiply(.5)
    dissipated = jnp.sum((getattr(result, diagnostic) * weights)[2:-2, 2:-2])
    assert float(work) > 0
    np.testing.assert_allclose(dissipated, work, rtol=1e-10, atol=1e-10)
