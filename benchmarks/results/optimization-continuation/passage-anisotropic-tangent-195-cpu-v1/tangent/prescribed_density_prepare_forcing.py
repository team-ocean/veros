@veros_kernel
def prepare_forcing(state):
    vs = state.variables
    settings = state.settings
    assert settings.enable_partial_cells and (not settings.enable_conserve_energy)
    assert settings.eq_of_state_type == 1 and (not settings.enable_streamfunction)
    vs.p_hydro, pressure_jump_u, pressure_jump_v = face_average_pressure(vs.passage_pressure_density_fixed, vs.dzt * vs.hfacT, vs.dzt * vs.hfacU, vs.dzt * vs.hfacV, vs.zw, grav=settings.grav, rho0=settings.rho_0)
    vs.du = update_add(vs.du, at[2:-2, 2:-2, :, vs.tau], -pressure_jump_u[2:-2, 2:-2, :] / (vs.cost[npx.newaxis, 2:-2, npx.newaxis] * vs.dxu[2:-2, npx.newaxis, npx.newaxis]) * vs.maskU[2:-2, 2:-2, :])
    vs.dv = update_add(vs.dv, at[2:-2, 2:-2, :, vs.tau], -pressure_jump_v[2:-2, 2:-2, :] / vs.dyu[npx.newaxis, 2:-2, npx.newaxis] * vs.maskV[2:-2, 2:-2, :])
    vs.u = update(vs.u, at[:, :, :, vs.taup1], vs.u[:, :, :, vs.tau] + settings.dt_mom * (vs.du_mix + (1.5 + settings.AB_eps) * vs.du[:, :, :, vs.tau] - (0.5 + settings.AB_eps) * vs.du[:, :, :, vs.taum1]) * vs.maskU)
    vs.v = update(vs.v, at[:, :, :, vs.taup1], vs.v[:, :, :, vs.tau] + settings.dt_mom * (vs.dv_mix + (1.5 + settings.AB_eps) * vs.dv[:, :, :, vs.tau] - (0.5 + settings.AB_eps) * vs.dv[:, :, :, vs.taum1]) * vs.maskV)
    uloc = allocate(state.dimensions, ('xt', 'yt'))
    vloc = allocate(state.dimensions, ('xt', 'yt'))
    uloc = update(uloc, at[2:-2, 2:-2], npx.sum(vs.u[2:-2, 2:-2, :, vs.taup1] * vs.maskU[2:-2, 2:-2, :] * cell_thickness(state, 'U')[2:-2, 2:-2], axis=2) / settings.dt_mom)
    vloc = update(vloc, at[2:-2, 2:-2], npx.sum(vs.v[2:-2, 2:-2, :, vs.taup1] * vs.maskV[2:-2, 2:-2, :] * cell_thickness(state, 'V')[2:-2, 2:-2], axis=2) / settings.dt_mom)
    uloc = mainutils.enforce_boundaries(uloc, settings.enable_cyclic_x)
    vloc = mainutils.enforce_boundaries(vloc, settings.enable_cyclic_x)
    forc = allocate(state.dimensions, ('xt', 'yt'))
    forc = update(forc, at[2:-2, 2:-2], (uloc[2:-2, 2:-2] - uloc[1:-3, 2:-2]) / (vs.cost[2:-2] * vs.dxt[2:-2, npx.newaxis]) + (vs.cosu[2:-2] * vloc[2:-2, 2:-2] - vs.cosu[1:-3] * vloc[2:-2, 1:-3]) / (vs.cost[2:-2] * vs.dyt[2:-2]) - vs.psi[2:-2, 2:-2, vs.tau] / (settings.grav * settings.dt_mom * settings.dt_tracer) * vs.maskT[2:-2, 2:-2, -1])
    vs.psi = update(vs.psi, at[:, :, vs.taup1], 2 * vs.psi[:, :, vs.tau] - vs.psi[:, :, vs.taum1])
    return (KernelOutput(du=vs.du, dv=vs.dv, u=vs.u, v=vs.v, psi=vs.psi, p_hydro=vs.p_hydro), forc)
