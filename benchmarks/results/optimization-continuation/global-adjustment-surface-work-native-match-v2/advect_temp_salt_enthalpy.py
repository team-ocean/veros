@veros_kernel
def advect_temp_salt_enthalpy(state):
    """
    integrate temperature and salinity and diagnose sources of dynamic enthalpy
    """
    vs = state.variables
    settings = state.settings
    vs.dtemp = advect_temperature(state).dtemp
    vs.dsalt = advect_salinity(state).dsalt
    if settings.enable_conserve_energy:
        '\n        advection of dynamic enthalpy\n        '
        vs.dHd = update(vs.dHd, at[2:-2, 2:-2, :, vs.tau], 0)
        vs.dHd = update_add(vs.dHd, at[..., vs.tau], advect_tracer(state, vs.Hd[..., vs.tau]))
        '\n        changes in dyn. Enthalpy due to advection\n        '
        diss = allocate(state.dimensions, ('xt', 'yt', 'zt'))
        diss = update(diss, at[2:-2, 2:-2, :], settings.grav / settings.rho_0 * (-vs.int_drhodT[2:-2, 2:-2, :, vs.tau] * vs.dtemp[2:-2, 2:-2, :, vs.tau] - vs.int_drhodS[2:-2, 2:-2, :, vs.tau] * vs.dsalt[2:-2, 2:-2, :, vs.tau]) - vs.dHd[2:-2, 2:-2, :, vs.tau])
        '\n        contribution by vertical advection is - g rho w / rho0, substract this also\n        '
        diss = update_add(diss, at[:, :, :-1], -0.25 * settings.grav / settings.rho_0 * vs.w[:, :, :-1, vs.tau] * (vs.rho[:, :, :-1, vs.tau] + vs.rho[:, :, 1:, vs.tau]) * vs.dzw[npx.newaxis, npx.newaxis, :-1] / vs.dzt[npx.newaxis, npx.newaxis, :-1])
        diss = update_add(diss, at[:, :, 1:], -0.25 * settings.grav / settings.rho_0 * vs.w[:, :, :-1, vs.tau] * (vs.rho[:, :, 1:, vs.tau] + vs.rho[:, :, :-1, vs.tau]) * vs.dzw[npx.newaxis, npx.newaxis, :-1] / vs.dzt[npx.newaxis, npx.newaxis, 1:])
    if settings.enable_conserve_energy and settings.enable_tke:
        '\n        dissipation by advection interpolated on W-grid\n        '
        vs.P_diss_adv = diffusion.dissipation_on_wgrid(state, diss, vs.kbot)
        '\n        distribute P_diss_adv over domain, prevent draining of TKE\n        '
        fxa = npx.sum(vs.area_t[2:-2, 2:-2, npx.newaxis] * vs.P_diss_adv[2:-2, 2:-2, :-1] * vs.dzw[npx.newaxis, npx.newaxis, :-1] * vs.maskW[2:-2, 2:-2, :-1]) + npx.sum(0.5 * vs.area_t[2:-2, 2:-2] * vs.P_diss_adv[2:-2, 2:-2, -1] * vs.dzw[-1] * vs.maskW[2:-2, 2:-2, -1])
        from veros.core.tke_energy import redistribute
        volume = vs.area_t[2:-2, 2:-2, npx.newaxis] * vs.dzw * vs.maskW[2:-2, 2:-2]
        volume = update(volume, at[..., -1], volume[..., -1] * 0.5)
        available = vs.tke[2:-2, 2:-2, :, vs.tau]
        if settings.enable_partial_cells:
            from veros.core.geometry import wgrid_thickness
            nominal = npx.broadcast_to(vs.dzw, vs.maskW.shape)
            nominal = update(nominal, at[..., -1], nominal[..., -1] * 0.5)
            available = available * wgrid_thickness(state)[2:-2, 2:-2] / nominal[2:-2, 2:-2]
        work = select_surface_work(global_sum(fxa), available, volume, settings.dt_mom, vs.itt, activation_iteration, redistribute)
        vs.P_diss_adv = update(vs.P_diss_adv, at[2:-2, 2:-2], work)
        jax.debug.callback(record, dict(global_power=global_sum(fxa)))
    '\n    Adam Bashforth time stepping for advection\n    '
    vs.temp = update(vs.temp, at[:, :, :, vs.taup1], vs.temp[:, :, :, vs.tau] + settings.dt_tracer * ((1.5 + settings.AB_eps) * vs.dtemp[:, :, :, vs.tau] - (0.5 + settings.AB_eps) * vs.dtemp[:, :, :, vs.taum1]) * vs.maskT)
    vs.salt = update(vs.salt, at[:, :, :, vs.taup1], vs.salt[:, :, :, vs.tau] + settings.dt_tracer * ((1.5 + settings.AB_eps) * vs.dsalt[:, :, :, vs.tau] - (0.5 + settings.AB_eps) * vs.dsalt[:, :, :, vs.taum1]) * vs.maskT)
    return KernelOutput(temp=vs.temp, salt=vs.salt, dtemp=vs.dtemp, dsalt=vs.dsalt, dHd=vs.dHd, P_diss_adv=vs.P_diss_adv)
