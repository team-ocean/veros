from veros import veros_kernel, veros_routine, KernelOutput, runtime_settings
from veros.variables import allocate
from veros.core.utilities import pad_z_edges
from veros.core.geometry import cell_thickness, wgrid_thickness
from veros.core.operators import numpy as npx, update, update_add, update_multiply, at, stable_divide


@veros_kernel
def _calc_cr(rjp, rj, rjm, vel):
    """
    Calculates cr value used in superbee advection scheme
    """
    eps = 1e-20  # prevent division by 0
    return stable_divide(npx.where(vel > 0.0, rjm, rjp), npx.where(npx.abs(rj) < eps, eps, rj))


@veros_kernel
def limiter(cr):
    return npx.maximum(npx.clip(2 * cr, 0, 1), npx.clip(cr, 0, 2))


@veros_kernel(static_args=("axis", "scheme"))
def _adv_flux(state, vel, var, mask, dx, axis, scheme):
    vs = state.variables
    settings = state.settings

    if axis == 0:
        sm1, s, sp1, sp2 = ((slice(1 + n, -2 + n or None), slice(2, -2), slice(None)) for n in range(-1, 3))
        dx = (
            dx[1:-2, 2:-2]
            if dx.ndim == 3
            else vs.cost[npx.newaxis, 2:-2, npx.newaxis] * dx[1:-2, npx.newaxis, npx.newaxis]
        )
    elif axis == 1:
        sm1, s, sp1, sp2 = ((slice(2, -2), slice(1 + n, -2 + n or None), slice(None)) for n in range(-1, 3))
        dx = dx[2:-2, 1:-2] if dx.ndim == 3 else (vs.cost * dx)[npx.newaxis, 1:-2, npx.newaxis]
    elif axis == 2:
        sm1, s, sp1, sp2 = ((slice(2, -2), slice(2, -2), slice(1 + n, -2 + n or None)) for n in range(-1, 3))
        dx = dx[2:-2, 2:-2, :-1] if dx.ndim == 3 else dx[npx.newaxis, npx.newaxis, :-1]
        vel, var, mask = (pad_z_edges(a) for a in (vel, var, mask))
    else:
        raise ValueError("axis must be 0, 1, or 2")

    rjp = (var[sp2] - var[sp1]) * mask[sp1]
    rj = (var[sp1] - var[s]) * mask[s]
    rjm = (var[s] - var[sm1]) * mask[sm1]
    speed = vel[s]
    transport = speed
    if axis == 1:
        transport = speed * vs.cosu[npx.newaxis, 1:-2, npx.newaxis]

    if scheme == "upwind3":
        right = rjp - rj
        left = rj - rjm
        return 0.5 * (transport * (var[sp1] + var[s] - (right + left) / 6) + npx.abs(transport) * (right - left) / 6)

    courant = npx.abs(transport * settings.dt_tracer / dx)
    if scheme == "dst3":
        gradient = npx.where(speed > 0, rjm, rjp)
        limit = 1e20
        saturated = npx.abs(rj) * limit <= npx.abs(gradient)
        ratio = npx.where(saturated, npx.copysign(limit, gradient * rj), gradient / npx.where(saturated, 1.0, rj))
        coefficient = ((2 - courant) * (1 - courant) + (1 - courant**2) * ratio) / 6
        coefficient = npx.clip(npx.minimum(coefficient, ratio * (1 - courant) / (courant + 1e-20)), 0, 1)
        # PyOM 2.3.1 uses the face velocity for the DST3 flux and the metric-scaled velocity for the Courant number.
        return speed * npx.where(speed > 0, var[s] + coefficient * rj, var[sp1] - coefficient * rj)

    cr = limiter(_calc_cr(rjp, rj, rjm, speed))
    return 0.5 * (transport * (var[sp1] + var[s]) - npx.abs(transport) * ((1.0 - cr) + courant * cr) * rj)


@veros_kernel
def adv_flux_2nd(state, var):
    """
    2nd order advective tracer flux
    """
    vs = state.variables

    adv_fe = allocate(state.dimensions, ("xt", "yt", "zt"))
    adv_fn = allocate(state.dimensions, ("xt", "yt", "zt"))
    adv_ft = allocate(state.dimensions, ("xt", "yt", "zt"))

    adv_fe = update(
        adv_fe,
        at[1:-2, 2:-2, :],
        0.5 * (var[1:-2, 2:-2, :] + var[2:-1, 2:-2, :]) * vs.u[1:-2, 2:-2, :, vs.tau] * vs.maskU[1:-2, 2:-2, :],
    )
    adv_fn = update(
        adv_fn,
        at[2:-2, 1:-2, :],
        vs.cosu[npx.newaxis, 1:-2, npx.newaxis]
        * 0.5
        * (var[2:-2, 1:-2, :] + var[2:-2, 2:-1, :])
        * vs.v[2:-2, 1:-2, :, vs.tau]
        * vs.maskV[2:-2, 1:-2, :],
    )
    adv_ft = update(
        adv_ft,
        at[2:-2, 2:-2, :-1],
        0.5 * (var[2:-2, 2:-2, :-1] + var[2:-2, 2:-2, 1:]) * vs.w[2:-2, 2:-2, :-1, vs.tau] * vs.maskW[2:-2, 2:-2, :-1],
    )
    adv_ft = update(adv_ft, at[:, :, -1], 0.0)

    return adv_fe, adv_fn, adv_ft


@veros_kernel
def adv_flux_superbee(state, var):
    return adv_flux_high_order(state, var, "superbee")


@veros_kernel(static_args=("scheme",))
def adv_flux_high_order(state, var, scheme):
    """Return tracer fluxes for the Superbee, upwind3, or DST3 scheme."""
    vs = state.variables

    adv_fe = allocate(state.dimensions, ("xt", "yt", "zt"))
    adv_fn = allocate(state.dimensions, ("xt", "yt", "zt"))
    adv_ft = allocate(state.dimensions, ("xt", "yt", "zt"))

    adv_fe = update(adv_fe, at[1:-2, 2:-2, :], _adv_flux(state, vs.u[..., vs.tau], var, vs.maskU, vs.dxt, 0, scheme))
    adv_fn = update(adv_fn, at[2:-2, 1:-2, :], _adv_flux(state, vs.v[..., vs.tau], var, vs.maskV, vs.dyt, 1, scheme))
    vertical_spacing = cell_thickness(state) if state.settings.enable_partial_cells else vs.dzt
    adv_ft = update(
        adv_ft, at[2:-2, 2:-2, :-1], _adv_flux(state, vs.w[..., vs.tau], var, vs.maskW, vertical_spacing, 2, scheme)
    )
    adv_ft = update(adv_ft, at[..., -1], 0.0)

    return adv_fe, adv_fn, adv_ft


@veros_routine
def calculate_velocity_on_wgrid(state):
    vs = state.variables
    vs.update(calculate_velocity_on_wgrid_kernel(state))


@veros_kernel
def calculate_velocity_on_wgrid_kernel(state):
    """Project occupied transports onto W volumes, including the surface half cell."""
    vs = state.variables
    fraction_u = vs.hfacU if state.settings.enable_partial_cells else vs.maskU
    fraction_v = vs.hfacV if state.settings.enable_partial_cells else vs.maskV
    w_thickness = vs.dzw
    if not runtime_settings.pyom_compatibility_mode:
        w_thickness = update(w_thickness, at[-1], 0.5 * w_thickness[-1])

    # lateral advection velocities on W grid
    vs.u_wgrid = update(
        vs.u_wgrid,
        at[:, :, :-1],
        vs.u[:, :, 1:, vs.tau]
        * fraction_u[:, :, 1:]
        * 0.5
        * vs.dzt[npx.newaxis, npx.newaxis, 1:]
        / w_thickness[npx.newaxis, npx.newaxis, :-1]
        + vs.u[:, :, :-1, vs.tau]
        * fraction_u[:, :, :-1]
        * 0.5
        * vs.dzt[npx.newaxis, npx.newaxis, :-1]
        / w_thickness[npx.newaxis, npx.newaxis, :-1],
    )
    vs.v_wgrid = update(
        vs.v_wgrid,
        at[:, :, :-1],
        vs.v[:, :, 1:, vs.tau]
        * fraction_v[:, :, 1:]
        * 0.5
        * vs.dzt[npx.newaxis, npx.newaxis, 1:]
        / w_thickness[npx.newaxis, npx.newaxis, :-1]
        + vs.v[:, :, :-1, vs.tau]
        * fraction_v[:, :, :-1]
        * 0.5
        * vs.dzt[npx.newaxis, npx.newaxis, :-1]
        / w_thickness[npx.newaxis, npx.newaxis, :-1],
    )
    vs.u_wgrid = update(
        vs.u_wgrid, at[:, :, -1], vs.u[:, :, -1, vs.tau] * fraction_u[:, :, -1] * 0.5 * vs.dzt[-1:] / w_thickness[-1:]
    )
    vs.v_wgrid = update(
        vs.v_wgrid, at[:, :, -1], vs.v[:, :, -1, vs.tau] * fraction_v[:, :, -1] * 0.5 * vs.dzt[-1:] / w_thickness[-1:]
    )

    # redirect velocity at bottom and at topography
    vs.u_wgrid = update(
        vs.u_wgrid,
        at[:, :, 0],
        vs.u_wgrid[:, :, 0] + vs.u[:, :, 0, vs.tau] * fraction_u[:, :, 0] * 0.5 * vs.dzt[0] / w_thickness[0],
    )
    vs.v_wgrid = update(
        vs.v_wgrid,
        at[:, :, 0],
        vs.v_wgrid[:, :, 0] + vs.v[:, :, 0, vs.tau] * fraction_v[:, :, 0] * 0.5 * vs.dzt[0] / w_thickness[0],
    )
    mask = vs.maskW[:-1, :, :-1] * vs.maskW[1:, :, :-1]
    vs.u_wgrid = update_add(
        vs.u_wgrid,
        at[:-1, :, 1:],
        (
            vs.u_wgrid[:-1, :, :-1]
            * w_thickness[npx.newaxis, npx.newaxis, :-1]
            / w_thickness[npx.newaxis, npx.newaxis, 1:]
        )
        * (1.0 - mask),
    )
    vs.u_wgrid = update_multiply(vs.u_wgrid, at[:-1, :, :-1], mask)
    mask = vs.maskW[:, :-1, :-1] * vs.maskW[:, 1:, :-1]
    vs.v_wgrid = update_add(
        vs.v_wgrid,
        at[:, :-1, 1:],
        (
            vs.v_wgrid[:, :-1, :-1]
            * w_thickness[npx.newaxis, npx.newaxis, :-1]
            / w_thickness[npx.newaxis, npx.newaxis, 1:]
        )
        * (1.0 - mask),
    )
    vs.v_wgrid = update_multiply(vs.v_wgrid, at[:, :-1, :-1], mask)

    # vertical advection velocity on W grid from continuity
    vs.w_wgrid = update(vs.w_wgrid, at[:, :, 0], 0.0)
    vs.w_wgrid = update(
        vs.w_wgrid,
        at[1:, 1:, :],
        npx.cumsum(
            -w_thickness[npx.newaxis, npx.newaxis, :]
            * (
                (vs.u_wgrid[1:, 1:, :] - vs.u_wgrid[:-1, 1:, :])
                / (vs.cost[npx.newaxis, 1:, npx.newaxis] * vs.dxt[1:, npx.newaxis, npx.newaxis])
                + (
                    vs.cosu[npx.newaxis, 1:, npx.newaxis] * vs.v_wgrid[1:, 1:, :]
                    - vs.cosu[npx.newaxis, :-1, npx.newaxis] * vs.v_wgrid[1:, :-1, :]
                )
                / (vs.cost[npx.newaxis, 1:, npx.newaxis] * vs.dyt[npx.newaxis, 1:, npx.newaxis])
            ),
            axis=2,
        ),
    )

    return KernelOutput(u_wgrid=vs.u_wgrid, v_wgrid=vs.v_wgrid, w_wgrid=vs.w_wgrid)


@veros_kernel
def adv_flux_superbee_wgrid(state, var):
    return adv_flux_high_order_wgrid(state, var, "superbee")


@veros_kernel(static_args=("scheme",))
def adv_flux_high_order_wgrid(state, var, scheme):
    """Return high-order tracer fluxes on the W grid."""
    vs = state.variables
    spacing_x, spacing_y, spacing_z = vs.dxt, vs.dyt, vs.dzw
    if state.settings.enable_partial_cells:
        spacing_x, spacing_y, spacing_z = wgrid_cfl_spacings(state)

    adv_fe = allocate(state.dimensions, ("xt", "yt", "zt"))
    adv_fn = allocate(state.dimensions, ("xt", "yt", "zt"))
    adv_ft = allocate(state.dimensions, ("xt", "yt", "zt"))

    maskUtr = allocate(state.dimensions, ("xt", "yt", "zw"))
    maskUtr = update(maskUtr, at[:-1, :, :], vs.maskW[1:, :, :] * vs.maskW[:-1, :, :])
    adv_fe = update(adv_fe, at[1:-2, 2:-2, :], _adv_flux(state, vs.u_wgrid, var, maskUtr, spacing_x, 0, scheme))

    maskVtr = allocate(state.dimensions, ("xt", "yt", "zw"))
    maskVtr = update(maskVtr, at[:, :-1, :], vs.maskW[:, 1:, :] * vs.maskW[:, :-1, :])
    adv_fn = update(adv_fn, at[2:-2, 1:-2, :], _adv_flux(state, vs.v_wgrid, var, maskVtr, spacing_y, 1, scheme))

    maskWtr = allocate(state.dimensions, ("xt", "yt", "zw"))
    maskWtr = update(maskWtr, at[:, :, :-1], vs.maskW[:, :, 1:] * vs.maskW[:, :, :-1])
    adv_ft = update(adv_ft, at[2:-2, 2:-2, :-1], _adv_flux(state, vs.w_wgrid, var, maskWtr, spacing_z, 2, scheme))
    adv_ft = update(adv_ft, at[..., -1], 0.0)

    return adv_fe, adv_fn, adv_ft


def wgrid_cfl_spacings(state):
    """Native reconstruction spacings scaled by occupied donor-volume fractions."""
    vs = state.variables
    nominal = npx.broadcast_to(vs.dzw, vs.maskW.shape)
    nominal = update(nominal, at[..., -1], 0.5 * nominal[..., -1])
    fraction = npx.ones_like(nominal)
    if state.settings.enable_partial_cells:
        fraction = wgrid_thickness(state) / nominal
    spacings = (
        vs.cost[npx.newaxis, :, npx.newaxis] * vs.dxt[:, npx.newaxis, npx.newaxis],
        (vs.cost * vs.dyt)[npx.newaxis, :, npx.newaxis],
        vs.dzw[npx.newaxis, npx.newaxis, :],
    )
    result = []
    for axis, (spacing, velocity) in enumerate(zip(spacings, (vs.u_wgrid, vs.v_wgrid, vs.w_wgrid))):
        donor = npx.where(velocity >= 0, fraction, npx.roll(fraction, -1, axis=axis))
        distance = spacing * donor
        result.append(npx.where(donor == 0, 1, distance))
    return tuple(result)


@veros_kernel
def adv_flux_upwind_wgrid(state, var):
    """
    Calculates advection of a tracer defined on Wgrid
    """
    vs = state.variables

    adv_fe = allocate(state.dimensions, ("xt", "yt", "zt"))
    adv_fn = allocate(state.dimensions, ("xt", "yt", "zt"))
    adv_ft = allocate(state.dimensions, ("xt", "yt", "zt"))

    maskUtr = vs.maskW[2:-1, 2:-2, :] * vs.maskW[1:-2, 2:-2, :]
    rj = (var[2:-1, 2:-2, :] - var[1:-2, 2:-2, :]) * maskUtr
    adv_fe = update(
        adv_fe,
        at[1:-2, 2:-2, :],
        vs.u_wgrid[1:-2, 2:-2, :] * (var[2:-1, 2:-2, :] + var[1:-2, 2:-2, :]) * 0.5
        - npx.abs(vs.u_wgrid[1:-2, 2:-2, :]) * rj * 0.5,
    )

    maskVtr = vs.maskW[2:-2, 2:-1, :] * vs.maskW[2:-2, 1:-2, :]
    rj = (var[2:-2, 2:-1, :] - var[2:-2, 1:-2, :]) * maskVtr
    adv_fn = update(
        adv_fn,
        at[2:-2, 1:-2, :],
        vs.cosu[npx.newaxis, 1:-2, npx.newaxis]
        * vs.v_wgrid[2:-2, 1:-2, :]
        * (var[2:-2, 2:-1, :] + var[2:-2, 1:-2, :])
        * 0.5
        - npx.abs(vs.cosu[npx.newaxis, 1:-2, npx.newaxis] * vs.v_wgrid[2:-2, 1:-2, :]) * rj * 0.5,
    )

    maskWtr = vs.maskW[2:-2, 2:-2, 1:] * vs.maskW[2:-2, 2:-2, :-1]
    rj = (var[2:-2, 2:-2, 1:] - var[2:-2, 2:-2, :-1]) * maskWtr
    adv_ft = update(
        adv_ft,
        at[2:-2, 2:-2, :-1],
        vs.w_wgrid[2:-2, 2:-2, :-1] * (var[2:-2, 2:-2, 1:] + var[2:-2, 2:-2, :-1]) * 0.5
        - npx.abs(vs.w_wgrid[2:-2, 2:-2, :-1]) * rj * 0.5,
    )
    adv_ft = update(adv_ft, at[:, :, -1], 0.0)

    return adv_fe, adv_fn, adv_ft
