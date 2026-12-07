@veros_kernel
def barotropic_velocity_update(state, uloc, vloc):
    """
    solve for barotropic streamfunction
    """
    vs = state.variables
    settings = state.settings
    vs.dpsi = update(vs.dpsi, at[:, :, vs.taup1], mainutils.enforce_boundaries(vs.dpsi[:, :, vs.taup1], settings.enable_cyclic_x))
    line_forc = allocate(state.dimensions, ('isle',))
    if state.dimensions['isle'] > 1:
        line_forc = update(line_forc, at[1:], line_integrals.line_integrals(state, uloc=uloc[..., npx.newaxis], vloc=vloc[..., npx.newaxis], kind='same')[1:])
        uloc = update(uloc, at[...], 0.0)
        vloc = update(vloc, at[...], 0.0)
        uloc = update(uloc, at[1:, 1:], -1 * vs.maskU[1:, 1:, -1] * (vs.dpsi[1:, 1:, vs.taup1] - vs.dpsi[1:, :-1, vs.taup1]) / vs.dyt[npx.newaxis, 1:] * vs.hur[1:, 1:])
        vloc = update(vloc, at[1:, 1:], vs.maskV[1:, 1:, -1] * (vs.dpsi[1:, 1:, vs.taup1] - vs.dpsi[:-1, 1:, vs.taup1]) / (vs.cosu[npx.newaxis, 1:] * vs.dxt[1:, npx.newaxis]) * vs.hvr[1:, 1:])
        line_forc = update_add(line_forc, at[1:], -line_integrals.line_integrals(state, uloc=uloc[..., npx.newaxis], vloc=vloc[..., npx.newaxis], kind='same')[1:])
        vs.dpsin = update(vs.dpsin, at[1:, vs.tau], reference_dense_solve(vs.line_psin[1:, 1:], line_forc[1:]))
    vs.psi = update(vs.psi, at[:, :, vs.taup1], vs.psi[:, :, vs.tau] + settings.dt_mom * ((1.5 + settings.AB_eps) * vs.dpsi[:, :, vs.taup1] - (0.5 + settings.AB_eps) * vs.dpsi[:, :, vs.tau]))
    vs.psi = update_add(vs.psi, at[:, :, vs.taup1], settings.dt_mom * npx.sum(((1.5 + settings.AB_eps) * vs.dpsin[1:, vs.tau] - (0.5 + settings.AB_eps) * vs.dpsin[1:, vs.taum1]) * vs.psin[:, :, 1:], axis=2))
    vs.u = update(vs.u, at[:, :, :, vs.taup1], vs.u[:, :, :, vs.tau] + settings.dt_mom * (vs.du_mix + (1.5 + settings.AB_eps) * vs.du[:, :, :, vs.tau] - (0.5 + settings.AB_eps) * vs.du[:, :, :, vs.taum1]) * vs.maskU)
    vs.v = update(vs.v, at[:, :, :, vs.taup1], vs.v[:, :, :, vs.tau] + settings.dt_mom * (vs.dv_mix + (1.5 + settings.AB_eps) * vs.dv[:, :, :, vs.tau] - (0.5 + settings.AB_eps) * vs.dv[:, :, :, vs.taum1]) * vs.maskV)
    uloc = npx.sum(vs.u[:, :, :, vs.taup1] * vs.maskU * vs.dzt, axis=2)
    vloc = npx.sum(vs.v[:, :, :, vs.taup1] * vs.maskV * vs.dzt, axis=2)
    vs.u = update_add(vs.u, at[:, :, :, vs.taup1], -uloc[:, :, npx.newaxis] * vs.maskU * vs.hur[:, :, npx.newaxis])
    vs.v = update_add(vs.v, at[:, :, :, vs.taup1], -vloc[:, :, npx.newaxis] * vs.maskV * vs.hvr[:, :, npx.newaxis])
    vs.u = update_add(vs.u, at[2:-2, 2:-2, :, vs.taup1], -1 * vs.maskU[2:-2, 2:-2, :] * (vs.psi[2:-2, 2:-2, vs.taup1, npx.newaxis] - vs.psi[2:-2, 1:-3, vs.taup1, npx.newaxis]) / vs.dyt[npx.newaxis, 2:-2, npx.newaxis] * vs.hur[2:-2, 2:-2, npx.newaxis])
    vs.v = update_add(vs.v, at[2:-2, 2:-2, :, vs.taup1], vs.maskV[2:-2, 2:-2, :] * (vs.psi[2:-2, 2:-2, vs.taup1, npx.newaxis] - vs.psi[1:-3, 2:-2, vs.taup1, npx.newaxis]) / (vs.cosu[2:-2, npx.newaxis] * vs.dxt[2:-2, npx.newaxis, npx.newaxis]) * vs.hvr[2:-2, 2:-2][:, :, npx.newaxis])
    return KernelOutput(u=vs.u, v=vs.v, psi=vs.psi, dpsi=vs.dpsi, dpsin=vs.dpsin)
