@veros_kernel
def momentum_advection(state):
    """Second-order finite-volume advection of momentum."""
    vs = state.variables
    thickness_u = cell_thickness(state, 'U')
    thickness_v = cell_thickness(state, 'V')
    '\n    Code from MITgcm\n    '
    utr = vs.u[..., vs.tau] * vs.maskU * vs.dyt[npx.newaxis, :, npx.newaxis] * thickness_u
    vtr = thickness_v * vs.cosu[npx.newaxis, :, npx.newaxis] * vs.dxt[:, npx.newaxis, npx.newaxis] * vs.v[..., vs.tau] * vs.maskV
    wtr = vs.w[..., vs.tau] * vs.maskW * vs.area_t[:, :, npx.newaxis]
    '\n    for zonal momentum\n    '
    flux_east = allocate(state.dimensions, ('xu', 'yt', 'zt'))
    flux_north = allocate(state.dimensions, ('xt', 'yu', 'zt'))
    flux_top = allocate(state.dimensions, ('xt', 'yt', 'zw'))
    flux_east = update(flux_east, at[1:-2, 2:-2], 0.25 * (vs.u[1:-2, 2:-2, :, vs.tau] + vs.u[2:-1, 2:-2, :, vs.tau]) * (utr[2:-1, 2:-2] + utr[1:-2, 2:-2]))
    flux_north = update(flux_north, at[2:-2, 1:-2], 0.25 * (vs.u[2:-2, 1:-2, :, vs.tau] + vs.u[2:-2, 2:-1, :, vs.tau]) * (vtr[3:-1, 1:-2] + vtr[2:-2, 1:-2]))
    flux_top = update(flux_top, at[2:-2, 2:-2, :-1], 0.25 * (vs.u[2:-2, 2:-2, 1:, vs.tau] + vs.u[2:-2, 2:-2, :-1, vs.tau]) * (wtr[2:-2, 2:-2, :-1] + wtr[3:-1, 2:-2, :-1]))
    vs.du_adv = update(vs.du_adv, at[2:-2, 2:-2], -1 * vs.maskU[2:-2, 2:-2] * (flux_east[2:-2, 2:-2] - flux_east[1:-3, 2:-2] + flux_north[2:-2, 2:-2] - flux_north[2:-2, 1:-3]) / (thickness_u[2:-2, 2:-2] * vs.area_u[2:-2, 2:-2, npx.newaxis]))
    tmp = vs.maskU / (thickness_u * vs.area_u[:, :, npx.newaxis])
    vs.du_adv = vs.du_adv - tmp * flux_top
    vs.du_adv = update_add(vs.du_adv, at[:, :, 1:], tmp[:, :, 1:] * flux_top[:, :, :-1])
    '\n    for meridional momentum\n    '
    flux_top = update(flux_top, at[...], 0.0)
    flux_east = update(flux_east, at[1:-2, 2:-2], 0.25 * (vs.v[1:-2, 2:-2, :, vs.tau] + vs.v[2:-1, 2:-2, :, vs.tau]) * (utr[1:-2, 3:-1] + utr[1:-2, 2:-2]))
    flux_north = update(flux_north, at[2:-2, 1:-2], 0.25 * (vs.v[2:-2, 1:-2, :, vs.tau] + vs.v[2:-2, 2:-1, :, vs.tau]) * (vtr[2:-2, 2:-1] + vtr[2:-2, 1:-2]))
    flux_top = update(flux_top, at[2:-2, 2:-2, :-1], 0.25 * (vs.v[2:-2, 2:-2, 1:, vs.tau] + vs.v[2:-2, 2:-2, :-1, vs.tau]) * (wtr[2:-2, 2:-2, :-1] + wtr[2:-2, 3:-1, :-1]))
    vs.dv_adv = update(vs.dv_adv, at[2:-2, 2:-2], -1 * vs.maskV[2:-2, 2:-2] * (flux_east[2:-2, 2:-2] - flux_east[1:-3, 2:-2] + flux_north[2:-2, 2:-2] - flux_north[2:-2, 1:-3]) / (thickness_v[2:-2, 2:-2] * vs.area_v[2:-2, 2:-2, npx.newaxis]))
    tmp = vs.maskV / (thickness_v * vs.area_v[:, :, npx.newaxis])
    vs.dv_adv = vs.dv_adv - tmp * flux_top
    vs.dv_adv = update_add(vs.dv_adv, at[:, :, 1:], tmp[:, :, 1:] * flux_top[:, :, :-1])
    vs.du_adv = 0.0 * vs.du_adv
    vs.dv_adv = 0.0 * vs.dv_adv
    vs.du = update_add(vs.du, at[:, :, :, vs.tau], vs.du_adv)
    vs.dv = update_add(vs.dv, at[:, :, :, vs.tau], vs.dv_adv)
    return KernelOutput(du=vs.du, dv=vs.dv, du_adv=vs.du_adv, dv_adv=vs.dv_adv)
