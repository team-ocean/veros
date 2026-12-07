@veros_kernel(static_args=('istemp', 'iso'))
def isoneutral_diffusion_kernel(state, tr, istemp, iso=True):
    vs = state.variables
    settings = state.settings
    if istemp:
        dtracer_iso = vs.dtemp_iso
    else:
        dtracer_iso = vs.dsalt_iso
    input_tracer = tr
    tr, dtracer_iso, flux_east, flux_north, flux_top = isoneutral_diffusion_tracer(state, tr, dtracer_iso, iso=iso, skew=not iso)
    out = {}
    if istemp:
        out.update(temp=tr, dtemp_iso=dtracer_iso)
    else:
        out.update(salt=tr, dsalt_iso=dtracer_iso)
    '\n    dissipation by isopycnal mixing\n    '
    if settings.enable_conserve_energy:
        if istemp:
            int_drhodX = vs.int_drhodT[:, :, :, vs.tau]
        else:
            int_drhodX = vs.int_drhodS[:, :, :, vs.tau]
        '\n        dissipation interpolated on W-grid\n        '
        diss = diffusion.compute_dissipation(state, int_drhodX, flux_east, flux_north)
        diss_wgrid = diffusion.dissipation_on_wgrid(state, diss, vs.kbot)
        if not iso:
            vs.P_diss_skew = vs.P_diss_skew + diss_wgrid
        else:
            vs.P_diss_iso = vs.P_diss_iso + diss_wgrid
        '\n        diagnose dissipation of dynamic enthalpy by explicit and implicit vertical mixing\n        '
        fxa = (-int_drhodX[2:-2, 2:-2, 1:] + int_drhodX[2:-2, 2:-2, :-1]) / vs.dzw[npx.newaxis, npx.newaxis, :-1]
        if not iso:
            vs.P_diss_skew = update_add(vs.P_diss_skew, at[2:-2, 2:-2, :-1], -settings.grav / settings.rho_0 * fxa * flux_top[2:-2, 2:-2, :-1] * vs.maskW[2:-2, 2:-2, :-1])
            out['P_diss_skew'] = vs.P_diss_skew
        else:
            vs.P_diss_iso = update_add(vs.P_diss_iso, at[2:-2, 2:-2, :-1], -settings.grav / settings.rho_0 * fxa * (flux_top[2:-2, 2:-2, :-1] * vs.maskW[2:-2, 2:-2, :-1] + vs.K_33[2:-2, 2:-2, :-1] * (tr[2:-2, 2:-2, 1:, vs.taup1] - tr[2:-2, 2:-2, :-1, vs.taup1]) / vs.dzw[npx.newaxis, npx.newaxis, :-1] * vs.maskW[2:-2, 2:-2, :-1]))
            out['P_diss_iso'] = vs.P_diss_iso
    if iso:

        def record_failure(_):
            owned = (slice(2, -2), slice(2, -2))
            i, j = witness_index
            patch = (slice(i - 1, i + 2), slice(j - 1, j + 2))
            jax.debug.callback(record_temp if istemp else record_salt, dict(old=input_tracer[..., vs.tau], pre=input_tracer[owned][..., vs.taup1], post=tr[owned][..., vs.taup1], x=flux_east[1:-2, 2:-2], y=flux_north[2:-2, 1:-2], z=flux_top[owned], derivative=int_drhodX, diagnosed=vs.P_diss_iso[owned], K33=vs.K_33[owned], kbot=vs.kbot[owned], area=vs.area_t[owned], wet=vs.maskT, hfacT=vs.hfacT[owned], dzt=vs.dzt, dzw=vs.dzw, zt=vs.zt, dxt=vs.dxt, dyt=vs.dyt, dxu=vs.dxu, dyu=vs.dyu, cost=vs.cost, cosu=vs.cosu, local_K=vs.K_iso[patch], local_K11=vs.K_11[patch], local_K22=vs.K_22[patch], local_Ax=vs.Ai_ez[patch], local_Ay=vs.Ai_nz[patch], local_Zx=vs.Ai_bx[patch], local_Zy=vs.Ai_by[patch], local_U=vs.hfacU[patch], local_V=vs.hfacV[patch]))
            return 0
        jax.lax.cond(npx.any(vs.itt == observed_iterations), record_failure, lambda _: 0, operand=None)
    return KernelOutput(**out)
