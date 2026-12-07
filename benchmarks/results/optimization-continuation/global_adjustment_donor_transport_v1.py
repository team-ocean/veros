"""Donor-cell TKE transport on the archived native W grid."""

import numpy as np


def post_solve_donor(state, energy, occupied_width, substeps):
    from jax import lax

    from veros.core import advection, utilities
    from veros.core.operators import at, update
    from veros.core.operators import numpy as npx

    vs = state.variables
    x_west = (slice(1, -2), slice(2, -2))
    x_east = (slice(2, -1), slice(2, -2))
    y_south = (slice(2, -2), slice(1, -2))
    y_north = (slice(2, -2), slice(2, -1))
    owned = (slice(2, -2), slice(2, -2))
    wet = vs.maskW[owned]
    nominal = update(vs.dzw, at[-1], 0.5 * vs.dzw[-1])
    area = vs.area_t[owned][..., None]
    volume = npx.where(wet, area * occupied_width, 1)

    # The archived native velocities already include the face's occupied transport.
    # Undo the W-grid velocity normalization without applying a second aperture.
    x = npx.where(
        vs.maskW[x_west] & vs.maskW[x_east],
        vs.u_wgrid[x_west] * vs.dyt[None, 2:-2, None] * nominal,
        0,
    )
    y = npx.where(
        vs.maskW[y_south] & vs.maskW[y_north],
        vs.v_wgrid[y_south] * vs.dxt[2:-2, None, None] * vs.cosu[None, 1:-2, None] * nominal,
        0,
    )
    z = npx.where(wet[..., :-1] & wet[..., 1:], vs.w_wgrid[owned][..., :-1] * area, 0)

    east, west = npx.maximum(x, 0), npx.maximum(-x, 0)
    north, south = npx.maximum(y, 0), npx.maximum(-y, 0)
    up = npx.pad(npx.maximum(z, 0), ((0, 0), (0, 0), (0, 1)))
    down = npx.pad(npx.maximum(-z, 0), ((0, 0), (0, 0), (1, 0)))
    dt_per_volume = state.settings.dt_tracer / (substeps * volume)
    outgoing_fraction = dt_per_volume * (east[1:] + west[:-1] + north[:, 1:] + south[:, :-1] + up + down)
    retained = npx.where(outgoing_fraction <= 1, 1 - outgoing_fraction, npx.nan)

    def substep(_, values):
        values = utilities.enforce_boundaries(values, state.settings.enable_cyclic_x)
        q = values[owned]
        incoming = (
            east[:-1] * values[1:-3, 2:-2]
            + west[1:] * values[3:-1, 2:-2]
            + north[:, :-1] * values[2:-2, 1:-3]
            + south[:, 1:] * values[2:-2, 3:-1]
        )
        incoming = incoming.at[..., 1:].add(up[..., :-1] * q[..., :-1])
        incoming = incoming.at[..., :-1].add(down[..., 1:] * q[..., 1:])
        return update(values, at[owned], retained * q + dt_per_volume * incoming)

    final = lax.fori_loop(0, substeps, substep, energy)
    fx, fy, fz = advection.adv_flux_upwind_wgrid(state, npx.ones_like(energy))
    horizontal = (fx[owned] - fx[1:-3, 2:-2]) / (vs.cost[None, 2:-2, None] * vs.dxt[2:-2, None, None]) + (
        fy[owned] - fy[2:-2, 1:-3]
    ) / (vs.cost[None, 2:-2, None] * vs.dyt[None, 2:-2, None])
    vertical = fz[owned] - npx.pad(fz[owned][..., :-1], ((0, 0), (0, 0), (1, 0)))
    unit_delta = -state.settings.dt_tracer * npx.where(wet, (nominal * horizontal + vertical) / occupied_width, 0)
    return final, dict(x=x, y=y, z=z, outgoing_fraction=outgoing_fraction, native_unit_delta=unit_delta)


def oracle(stage, stock, volume, dt, substeps):
    """Use each owned face exactly once and transport extensive energy."""
    x, y, z = (np.array(stage[key]) for key in ("x", "y", "z"))
    wet = volume > 0
    np.testing.assert_array_equal(x[0], x[-1])
    np.testing.assert_array_equal(y[:, (0, -1)], 0)
    x, y = x[1:], y[:, 1:-1]
    safe_volume = np.where(wet, volume, 1)
    divergence = x - np.roll(x, 1, axis=0)
    divergence[:, :-1] += y
    divergence[:, 1:] -= y
    divergence[..., :-1] += z
    divergence[..., 1:] -= z
    unit_delta = -dt * divergence / safe_volume
    np.testing.assert_allclose(unit_delta[wet], stage["native_unit_delta"][wet], rtol=0, atol=5e-14)

    outflow = np.maximum(x, 0) + np.roll(np.maximum(-x, 0), 1, axis=0)
    outflow[:, :-1] += np.maximum(y, 0)
    outflow[:, 1:] += np.maximum(-y, 0)
    outflow[..., :-1] += np.maximum(z, 0)
    outflow[..., 1:] += np.maximum(-z, 0)
    outgoing = (dt / substeps) * outflow / safe_volume
    np.testing.assert_allclose(outgoing, stage["outgoing_fraction"], rtol=2e-13, atol=1e-15)
    q = np.where(wet, stock, 0).astype(np.longdouble)
    for _ in range(substeps):
        fx = x * np.where(x >= 0, q, np.roll(q, -1, axis=0))
        fy = y * np.where(y >= 0, q[:, :-1], q[:, 1:])
        fz = z * np.where(z >= 0, q[..., :-1], q[..., 1:])
        energy_delta = np.roll(fx, 1, axis=0) - fx
        energy_delta[:, :-1] -= fy
        energy_delta[:, 1:] += fy
        energy_delta[..., :-1] -= fz
        energy_delta[..., 1:] += fz
        q += (dt / substeps) * energy_delta / safe_volume
    return q, float(np.max(np.abs(unit_delta[wet]))), float(np.max(outgoing))
