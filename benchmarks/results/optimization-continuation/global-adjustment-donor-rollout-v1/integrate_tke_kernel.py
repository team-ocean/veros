@veros_kernel
def integrate_tke_kernel(state):
    """
    integrate Tke equation on W grid with surface flux boundary condition
    """
    vs = state.variables
    settings = state.settings
    nominal_width = npx.broadcast_to(vs.dzw, vs.maskW.shape)
    nominal_width = update(nominal_width, at[..., -1], 0.5 * nominal_width[..., -1])
    width = nominal_width
    if settings.enable_partial_cells:
        width = npx.where(vs.maskW, wgrid_thickness(state), nominal_width)
    interior_width = width[2:-2, 2:-2]
    conditional_outputs = {}
    flux_east = allocate(state.dimensions, ('xt', 'yt', 'zt'))
    flux_north = allocate(state.dimensions, ('xt', 'yt', 'zt'))
    flux_top = allocate(state.dimensions, ('xt', 'yt', 'zt'))
    dt_tke = settings.dt_mom
    '\n    Sources and sinks by vertical friction, vertical mixing, and non-conservative advection\n    '
    interior_work = update(vs.P_diss_v, at[..., -1], 0.0)
    forc = vs.K_diss_v - interior_work - vs.P_diss_adv
    '\n    store transfer due to vertical mixing from dyn. enthalpy by non-linear eq.of\n    state either to TKE or to heat\n    '
    if not settings.enable_store_cabbeling_heat:
        forc = forc - vs.P_diss_nonlin
    '\n    transfer part of dissipation of EKE to TKE\n    '
    if settings.enable_eke:
        forc = forc + vs.eke_diss_tke
    if settings.enable_idemix:
        '\n        transfer dissipation of internal waves to TKE\n        '
        forc = forc + vs.iw_diss
        '\n        store bottom friction either in TKE or internal waves\n        '
        if settings.enable_store_bottom_friction_tke:
            forc = forc + vs.K_diss_bot
    else:
        if settings.enable_eke:
            forc = forc + vs.eke_diss_iw
        elif settings.enable_store_cabbeling_heat:
            forc = forc + vs.K_diss_gm + vs.K_diss_h - vs.P_diss_skew - vs.P_diss_hmix - vs.P_diss_iso
        else:
            forc = forc + vs.K_diss_gm + vs.K_diss_h - vs.P_diss_skew
        forc = forc + vs.K_diss_bot
    '\n    vertical mixing and dissipation of TKE\n    '
    if settings.enable_partial_cells:
        forc = forc * (nominal_width / width)
    _, water_mask, edge_mask = utilities.create_water_masks(vs.kbot[2:-2, 2:-2], settings.nz)
    a_tri, b_tri, c_tri, d_tri, delta = (allocate(state.dimensions, ('xt', 'yt', 'zt'))[2:-2, 2:-2, :] for _ in range(5))
    delta = update(delta, at[:, :, :-1], dt_tke / vs.dzt[npx.newaxis, npx.newaxis, 1:] * settings.alpha_tke * 0.5 * (vs.kappaM[2:-2, 2:-2, :-1] + vs.kappaM[2:-2, 2:-2, 1:]))
    a_tri = update(a_tri, at[:, :, 1:-1], -delta[:, :, :-2] / interior_width[:, :, 1:-1])
    a_tri = update(a_tri, at[:, :, -1], -delta[:, :, -2] / interior_width[:, :, -1])
    b_tri = update(b_tri, at[:, :, 1:-1], 1 + (delta[:, :, 1:-1] + delta[:, :, :-2]) / interior_width[:, :, 1:-1] + dt_tke * settings.c_eps * vs.sqrttke[2:-2, 2:-2, 1:-1] / vs.mxl[2:-2, 2:-2, 1:-1])
    b_tri = update(b_tri, at[:, :, -1], 1 + delta[:, :, -2] / interior_width[:, :, -1] + dt_tke * settings.c_eps / vs.mxl[2:-2, 2:-2, -1] * vs.sqrttke[2:-2, 2:-2, -1])
    b_tri_edge = 1 + delta / interior_width + dt_tke * settings.c_eps / vs.mxl[2:-2, 2:-2, :] * vs.sqrttke[2:-2, 2:-2, :]
    c_tri = update(c_tri, at[:, :, :-1], -delta[:, :, :-1] / interior_width[:, :, :-1])
    d_tri = update(d_tri, at[...], vs.tke[2:-2, 2:-2, :, vs.tau] + dt_tke * forc[2:-2, 2:-2, :])
    d_tri = update_add(d_tri, at[:, :, -1], dt_tke * vs.forc_tke_surface[2:-2, 2:-2] / interior_width[:, :, -1])
    if settings.enable_tke_positive_diffusion:
        from veros.core.tke_energy import positive_diffusion_column
        old_rate = settings.c_eps * vs.sqrttke / vs.mxl
        buoyancy_rate = settings.c_eps * npx.sqrt(npx.maximum(1e-12, vs.Nsqr[..., vs.tau])) / npx.sqrt(2.0)
        damping_rate = npx.maximum(old_rate, buoyancy_rate)
        old_interior = old_rate[2:-2, 2:-2]
        sol, surface_rhs = positive_diffusion_column(a_tri, b_tri - dt_tke * old_interior, c_tri, d_tri, water_mask, edge_mask, b_tri_edge - dt_tke * old_interior, dt_tke * damping_rate[2:-2, 2:-2])
    else:
        sol = utilities.solve_implicit(a_tri, b_tri, c_tri, d_tri, water_mask, b_edge=b_tri_edge, edge_mask=edge_mask)
    jax.debug.callback(record, dict(a=a_tri, b=b_tri, c=c_tri, b_edge=b_tri_edge, rhs=d_tri, sol=sol, water=water_mask, edge=edge_mask, P_diss_v=vs.P_diss_v[2:-2, 2:-2], P_diss_nonlin=vs.P_diss_nonlin[2:-2, 2:-2], P_diss_adv=vs.P_diss_adv[2:-2, 2:-2], K_diss_v=vs.K_diss_v[2:-2, 2:-2], K_diss_bot=vs.K_diss_bot[2:-2, 2:-2], eke_diss_iw=vs.eke_diss_iw[2:-2, 2:-2], eke_diss_tke=vs.eke_diss_tke[2:-2, 2:-2], forc_tke_surface=vs.forc_tke_surface[2:-2, 2:-2], occupied_width=interior_width, nominal_width=nominal_width[2:-2, 2:-2], input_tke=vs.tke[2:-2, 2:-2, :, vs.tau], kappaM=vs.kappaM[2:-2, 2:-2], mwave=vs.mxl[2:-2, 2:-2], sqrttke=vs.sqrttke[2:-2, 2:-2]))
    vs.tke = update(vs.tke, at[2:-2, 2:-2, :, vs.taup1], npx.where(water_mask, sol, vs.tke[2:-2, 2:-2, :, vs.taup1]))
    '\n    store tke dissipation for diagnostics\n    '
    if settings.enable_tke_positive_diffusion:
        vs.tke_diss = damping_rate * npx.maximum(vs.tke[:, :, :, vs.taup1], 0.0)
    else:
        vs.tke_diss = settings.c_eps / vs.mxl * vs.sqrttke * vs.tke[:, :, :, vs.taup1]
    if settings.enable_partial_cells:
        vs.tke_diss = vs.tke_diss * (width / nominal_width)
    '\n    Add TKE if surface density flux drains TKE in uppermost box\n    '
    mask = vs.tke[2:-2, 2:-2, -1, vs.taup1] < 0.0
    vs.tke_surf_corr = update(vs.tke_surf_corr, at[2:-2, 2:-2], surface_rhs * interior_width[:, :, -1] / dt_tke if settings.enable_tke_positive_diffusion else npx.where(mask, -vs.tke[2:-2, 2:-2, -1, vs.taup1] * interior_width[:, :, -1] / dt_tke, 0.0))
    vs.tke = update(vs.tke, at[2:-2, 2:-2, -1, vs.taup1], npx.maximum(0.0, vs.tke[2:-2, 2:-2, -1, vs.taup1]))
    if settings.enable_tke_hor_diffusion:
        '\n        add tendency due to lateral diffusion\n        '
        flux_east = update(flux_east, at[:-1, :, :], settings.K_h_tke * (vs.tke[1:, :, :, vs.tau] - vs.tke[:-1, :, :, vs.tau]) / (vs.cost[npx.newaxis, :, npx.newaxis] * vs.dxu[:-1, npx.newaxis, npx.newaxis]) * vs.maskU[:-1, :, :])
        flux_north = update(flux_north, at[:, :-1, :], settings.K_h_tke * (vs.tke[:, 1:, :, vs.tau] - vs.tke[:, :-1, :, vs.tau]) / vs.dyu[npx.newaxis, :-1, npx.newaxis] * vs.maskV[:, :-1, :] * vs.cosu[npx.newaxis, :-1, npx.newaxis])
        flux_north = update(flux_north, at[:, -1, :], 0.0)
        if settings.enable_partial_cells:
            vs.tke = update_add(vs.tke, at[2:-2, 2:-2, :, vs.taup1], dt_tke * wgrid_horizontal_divergence(state, flux_east, flux_north))
        else:
            vs.tke = update_add(vs.tke, at[2:-2, 2:-2, :, vs.taup1], dt_tke * vs.maskW[2:-2, 2:-2, :] * ((flux_east[2:-2, 2:-2, :] - flux_east[1:-3, 2:-2, :]) / (vs.cost[npx.newaxis, 2:-2, npx.newaxis] * vs.dxt[2:-2, npx.newaxis, npx.newaxis]) + (flux_north[2:-2, 2:-2, :] - flux_north[2:-2, 1:-3, :]) / (vs.cost[npx.newaxis, 2:-2, npx.newaxis] * vs.dyt[npx.newaxis, 2:-2, npx.newaxis])))
    '\n    add tendency due to advection\n    '
    pretransport = vs.tke[..., vs.taup1]
    if settings.enable_tke_superbee_advection:
        flux_east, flux_north, flux_top = advection.adv_flux_superbee_wgrid(state, vs.tke[:, :, :, vs.tau])
    if settings.enable_tke_upwind_advection:
        flux_east, flux_north, flux_top = advection.adv_flux_upwind_wgrid(state, vs.tke[:, :, :, vs.tau])
    if settings.enable_tke_superbee_advection or settings.enable_tke_upwind_advection:
        vs.dtke = update(vs.dtke, at[2:-2, 2:-2, :, vs.tau], vs.maskW[2:-2, 2:-2, :] * (-(flux_east[2:-2, 2:-2, :] - flux_east[1:-3, 2:-2, :]) / (vs.cost[npx.newaxis, 2:-2, npx.newaxis] * vs.dxt[2:-2, npx.newaxis, npx.newaxis]) - (flux_north[2:-2, 2:-2, :] - flux_north[2:-2, 1:-3, :]) / (vs.cost[npx.newaxis, 2:-2, npx.newaxis] * vs.dyt[npx.newaxis, 2:-2, npx.newaxis])))
        vs.dtke = update_add(vs.dtke, at[:, :, 0, vs.tau], -flux_top[:, :, 0] / vs.dzw[0])
        vs.dtke = update_add(vs.dtke, at[:, :, 1:-1, vs.tau], -(flux_top[:, :, 1:-1] - flux_top[:, :, :-2]) / vs.dzw[1:-1])
        vs.dtke = update_add(vs.dtke, at[:, :, -1, vs.tau], -(flux_top[:, :, -1] - flux_top[:, :, -2]) / (0.5 * vs.dzw[-1]))
        if settings.enable_partial_cells:
            vs.dtke = update(vs.dtke, at[..., vs.tau], vs.dtke[..., vs.tau] * (nominal_width / width))
        '\n        Adam Bashforth time stepping\n        '
        vs.tke = update_add(vs.tke, at[:, :, :, vs.taup1], settings.dt_tracer * vs.dtke[:, :, :, vs.tau])
        conditional_outputs.update(dtke=vs.dtke)
    donor, metrics = post_solve_donor(state, pretransport, interior_width, substeps)
    old_euler = vs.tke[..., vs.taup1]
    use_old = vs.itt == 3
    result = npx.where(use_old, old_euler, donor)
    owned = (slice(2, -2), slice(2, -2))
    new_tendency = (donor[owned] - pretransport[owned]) / settings.dt_tracer
    vs.dtke = update(vs.dtke, at[2:-2, 2:-2, :, vs.tau], npx.where(use_old, vs.dtke[owned][..., vs.tau], new_tendency))
    conditional_outputs.update(dtke=vs.dtke)
    vs.tke = update(vs.tke, at[..., vs.taup1], result)
    jax.debug.callback(record_transport, dict(**metrics, old_euler=old_euler[owned], donor=donor[owned]))
    return KernelOutput(tke=vs.tke, tke_surf_corr=vs.tke_surf_corr, tke_diss=vs.tke_diss, **conditional_outputs)
