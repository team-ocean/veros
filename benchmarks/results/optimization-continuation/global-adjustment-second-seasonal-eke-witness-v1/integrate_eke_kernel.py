@veros_kernel
def integrate_eke_kernel(state):
    """
    integrate EKE equation on W grid
    """
    vs = state.variables
    settings = state.settings
    nominal_width = npx.broadcast_to(vs.dzw, vs.maskW.shape)
    nominal_width = update(nominal_width, at[..., -1], 0.5 * nominal_width[..., -1])
    width = nominal_width
    if settings.enable_partial_cells:
        width = npx.where(vs.maskW, wgrid_thickness(state), nominal_width)
    interior_width = width[2:-2, 2:-2]
    c_int = allocate(state.dimensions, ('xt', 'yt', 'zt'))
    flux_east = allocate(state.dimensions, ('xt', 'yt', 'zt'))
    flux_north = allocate(state.dimensions, ('xt', 'yt', 'zt'))
    flux_top = allocate(state.dimensions, ('xt', 'yt', 'zt'))
    '\n    forcing by dissipation by lateral friction and GM using TRM formalism or skew diffusion\n    '
    forc = vs.K_diss_gm + vs.K_diss_h - vs.P_diss_skew
    '\n    store transfer due to isopycnal and horizontal mixing from dyn. enthalpy\n    by non-linear eq.of state either to EKE or to heat\n    '
    if not settings.enable_store_cabbeling_heat:
        forc = forc - vs.P_diss_hmix - vs.P_diss_iso
    conditional_outputs = {}
    '\n    dissipation by local interior loss of balance with constant coefficient\n    '
    c_int = settings.eke_c_eps * vs.sqrteke / vs.eke_len * vs.maskW
    '\n    vertical diffusion of EKE,forcing and dissipation\n    '
    if settings.enable_partial_cells:
        forc = forc * (nominal_width / width)
    _, water_mask, edge_mask = utilities.create_water_masks(vs.kbot[2:-2, 2:-2], settings.nz)
    delta, a_tri, b_tri, c_tri, d_tri = (allocate(state.dimensions, ('xt', 'yt', 'zt'))[2:-2, 2:-2, :] for _ in range(5))
    delta = update(delta, at[:, :, :-1], settings.dt_tracer / vs.dzt[npx.newaxis, npx.newaxis, 1:] * 0.5 * (vs.kappaM[2:-2, 2:-2, :-1] + vs.kappaM[2:-2, 2:-2, 1:]) * settings.alpha_eke)
    a_tri = update(a_tri, at[:, :, 1:-1], -delta[:, :, :-2] / interior_width[:, :, 1:-1])
    a_tri = update(a_tri, at[:, :, -1], -delta[:, :, -2] / interior_width[:, :, -1])
    b_tri = update(b_tri, at[:, :, 1:-1], 1 + (delta[:, :, 1:-1] + delta[:, :, :-2]) / interior_width[:, :, 1:-1] + settings.dt_tracer * c_int[2:-2, 2:-2, 1:-1])
    b_tri = update(b_tri, at[:, :, -1], 1 + delta[:, :, -2] / interior_width[:, :, -1] + settings.dt_tracer * c_int[2:-2, 2:-2, -1])
    b_tri_edge = 1 + delta / interior_width + settings.dt_tracer * c_int[2:-2, 2:-2, :]
    c_tri = update(c_tri, at[:, :, :-1], -delta[:, :, :-1] / interior_width[:, :, :-1])
    d_tri = update(d_tri, at[:, :, :], vs.eke[2:-2, 2:-2, :, vs.tau] + settings.dt_tracer * forc[2:-2, 2:-2, :])
    sol = utilities.solve_implicit(a_tri, b_tri, c_tri, d_tri, water_mask, b_edge=b_tri_edge, edge_mask=edge_mask)
    vs.eke = update(vs.eke, at[2:-2, 2:-2, :, vs.taup1], npx.where(water_mask, sol, vs.eke[2:-2, 2:-2, :, vs.taup1]))
    '\n    store eke dissipation\n    '
    vs.eke_diss_iw = c_int * vs.eke[:, :, :, vs.taup1]
    if settings.enable_partial_cells:
        vs.eke_diss_iw = vs.eke_diss_iw * (width / nominal_width)
    vs.eke_diss_tke = update(vs.eke_diss_tke, at[...], 0.0)
    '\n    add tendency due to lateral diffusion\n    '
    flux_east = update(flux_east, at[:-1, :, :], 0.5 * npx.maximum(500.0, vs.K_gm[:-1, :, :] + vs.K_gm[1:, :, :]) * (vs.eke[1:, :, :, vs.tau] - vs.eke[:-1, :, :, vs.tau]) / (vs.cost[npx.newaxis, :, npx.newaxis] * vs.dxu[:-1, npx.newaxis, npx.newaxis]) * vs.maskU[:-1, :, :])
    flux_east = update(flux_east, at[-1, :, :], 0.0)
    flux_north = update(flux_north, at[:, :-1, :], 0.5 * npx.maximum(500.0, vs.K_gm[:, :-1, :] + vs.K_gm[:, 1:, :]) * (vs.eke[:, 1:, :, vs.tau] - vs.eke[:, :-1, :, vs.tau]) / vs.dyu[npx.newaxis, :-1, npx.newaxis] * vs.maskV[:, :-1, :] * vs.cosu[npx.newaxis, :-1, npx.newaxis])
    flux_north = update(flux_north, at[:, -1, :], 0.0)
    if settings.enable_partial_cells:
        vs.eke = update_add(vs.eke, at[2:-2, 2:-2, :, vs.taup1], settings.dt_tracer * wgrid_horizontal_divergence(state, flux_east, flux_north))
    else:
        vs.eke = update_add(vs.eke, at[2:-2, 2:-2, :, vs.taup1], settings.dt_tracer * vs.maskW[2:-2, 2:-2, :] * ((flux_east[2:-2, 2:-2, :] - flux_east[1:-3, 2:-2, :]) / (vs.cost[npx.newaxis, 2:-2, npx.newaxis] * vs.dxt[2:-2, npx.newaxis, npx.newaxis]) + (flux_north[2:-2, 2:-2, :] - flux_north[2:-2, 1:-3, :]) / (vs.cost[npx.newaxis, 2:-2, npx.newaxis] * vs.dyt[npx.newaxis, 2:-2, npx.newaxis])))
    '\n    add tendency due to advection\n    '
    horizontal = vs.eke[2:-2, 2:-2, :, vs.taup1]
    if settings.enable_eke_superbee_advection:
        flux_east, flux_north, flux_top = advection.adv_flux_superbee_wgrid(state, vs.eke[:, :, :, vs.tau])
    if settings.enable_eke_upwind_advection:
        flux_east, flux_north, flux_top = advection.adv_flux_upwind_wgrid(state, vs.eke[:, :, :, vs.tau])
    if settings.enable_eke_superbee_advection or settings.enable_eke_upwind_advection:
        vs.deke = update(vs.deke, at[2:-2, 2:-2, :, vs.tau], vs.maskW[2:-2, 2:-2, :] * (-(flux_east[2:-2, 2:-2, :] - flux_east[1:-3, 2:-2, :]) / (vs.cost[npx.newaxis, 2:-2, npx.newaxis] * vs.dxt[2:-2, npx.newaxis, npx.newaxis]) - (flux_north[2:-2, 2:-2, :] - flux_north[2:-2, 1:-3, :]) / (vs.cost[npx.newaxis, 2:-2, npx.newaxis] * vs.dyt[npx.newaxis, 2:-2, npx.newaxis])))
        vs.deke = update_add(vs.deke, at[:, :, 0, vs.tau], -flux_top[:, :, 0] / vs.dzw[0])
        vs.deke = update_add(vs.deke, at[:, :, 1:-1, vs.tau], -(flux_top[:, :, 1:-1] - flux_top[:, :, :-2]) / vs.dzw[npx.newaxis, npx.newaxis, 1:-1])
        vs.deke = update_add(vs.deke, at[:, :, -1, vs.tau], -(flux_top[:, :, -1] - flux_top[:, :, -2]) / (0.5 * vs.dzw[-1]))
        if settings.enable_partial_cells:
            vs.deke = update(vs.deke, at[..., vs.tau], vs.deke[..., vs.tau] * (nominal_width / width))
        '\n        Adam Bashforth time stepping\n        '
        vs.eke = update_add(vs.eke, at[:, :, :, vs.taup1], settings.dt_tracer * ((1.5 + settings.AB_eps) * vs.deke[:, :, :, vs.tau] - (0.5 + settings.AB_eps) * vs.deke[:, :, :, vs.taum1]))
        conditional_outputs.update(deke=vs.deke)

    def record_failure(_):
        owned = (slice(2, -2), slice(2, -2))
        jax.debug.callback(record, dict(incoming=vs.eke[owned][..., vs.tau], raw=sol, horizontal=horizontal, final=vs.eke[owned][..., vs.taup1], rhs=d_tri, a=a_tri, b=b_tri, c=c_tri, b_edge=b_tri_edge, water=water_mask, edge=edge_mask, c_int=c_int[owned], width=interior_width, nominal_width=nominal_width[owned], current_adv=vs.deke[owned][..., vs.tau], prior_adv=vs.deke[owned][..., vs.taum1], K_diss_gm=vs.K_diss_gm[owned], K_diss_h=vs.K_diss_h[owned], P_diss_skew=vs.P_diss_skew[owned], P_diss_hmix=vs.P_diss_hmix[owned], P_diss_iso=vs.P_diss_iso[owned]))
        return 0
    owned = (slice(2, -2), slice(2, -2))
    output_eke = vs.eke[owned][..., vs.taup1]
    negative_raw = npx.sum(water_mask & (sol < -energy_margin))
    negative_final = npx.sum(water_mask & (output_eke < -energy_margin))
    column_defect = npx.sum(npx.where(water_mask, interior_width * ((1 + settings.dt_tracer * c_int[owned]) * sol - d_tri), 0), axis=-1)
    nominal_volume = vs.area_t[owned][..., None] * nominal_width[owned] * water_mask
    iso_charge = npx.sum(vs.P_diss_iso[owned] * nominal_volume) * settings.dt_tracer * settings.rho_0
    witness = (31, 25, 13)
    x, y, z = witness
    native = (x + 2, y + 2, z)
    old_eke = vs.eke[*native, vs.tau]
    raw_eke = sol[witness]
    source_scale = settings.dt_tracer * nominal_width[owned][witness] / interior_width[witness]
    damping = settings.dt_tracer * c_int[native] * raw_eke
    lower_flux = npx.where(edge_mask[witness], 0, -a_tri[witness] * sol[x, y, z - 1])
    upper_flux = -c_tri[witness] * sol[x, y, z + 1]
    diagonal = npx.where(edge_mask[witness], b_tri_edge[witness], b_tri[witness])
    vertical = lower_flux + upper_flux - (diagonal - 1 - settings.dt_tracer * c_int[native]) * raw_eke
    horizontal_increment = horizontal[witness] - raw_eke
    advection_increment = settings.dt_tracer * ((1.5 + settings.AB_eps) * vs.deke[*native, vs.tau] - (0.5 + settings.AB_eps) * vs.deke[*native, vs.taum1])
    jax.debug.callback(record_eke_summary, dict(raw_minimum=npx.min(npx.where(water_mask, sol, npx.inf)), raw_negative=negative_raw, maximum_column_defect=npx.max(npx.abs(column_defect)), signed_isoneutral_charge_j=iso_charge, focal_incoming=old_eke, focal_raw=raw_eke, focal_rhs=d_tri[witness], focal_after_horizontal=horizontal[witness], focal_final=output_eke[witness], focal_gm=source_scale * vs.K_diss_gm[native], focal_horizontal_friction=source_scale * vs.K_diss_h[native], focal_skew=-source_scale * vs.P_diss_skew[native], focal_horizontal_tracer_mixing=-source_scale * vs.P_diss_hmix[native], focal_isoneutral=-source_scale * vs.P_diss_iso[native], focal_implicit_damping=-damping, focal_implicit_vertical_diffusion=vertical, focal_horizontal_diffusion=horizontal_increment, focal_advection=advection_increment, focal_K_iso=vs.K_iso[native], focal_K_gm=vs.K_gm[native]))
    jax.lax.cond(npx.any(vs.itt == observed_iterations) | (negative_raw > 0) | (negative_final > 0), record_failure, lambda _: 0, operand=None)
    return KernelOutput(eke=vs.eke, eke_diss_iw=vs.eke_diss_iw, eke_diss_tke=vs.eke_diss_tke, **conditional_outputs)
