@veros_kernel
def set_eke_diffusivities_kernel(state):
    """
    set skew diffusivity K_gm and isopycnal diffusivity K_iso
    set also vertical viscosity if TEM formalism is chosen
    """
    vs = state.variables
    settings = state.settings
    if settings.enable_eke:
        '\n        calculate Rossby radius as minimum of mid-latitude and equatorial R. rad.\n        '
        stratification_width = vs.dzw[npx.newaxis, npx.newaxis, :]
        if settings.enable_partial_cells:
            nominal_width = npx.broadcast_to(vs.dzw, vs.maskW.shape)
            nominal_width = update(nominal_width, at[..., -1], 0.5 * nominal_width[..., -1])
            stratification_width = stratification_width * (wgrid_thickness(state) / nominal_width)
        C_rossby = npx.sum(safe_sqrt(npx.maximum(0.0, vs.Nsqr[:, :, :, vs.tau])) * stratification_width * vs.maskW[:, :, :] / settings.pi, axis=2)
        vs.L_rossby = npx.minimum(C_rossby / npx.maximum(npx.abs(vs.coriolis_t), 1e-16), safe_sqrt(C_rossby / npx.maximum(2 * vs.beta, 1e-16)))
        '\n        calculate vertical viscosity and skew diffusivity\n        '
        vs.sqrteke = safe_sqrt(npx.maximum(0.0, vs.eke[:, :, :, vs.tau]))
        vs.L_rhines = safe_sqrt(vs.sqrteke / npx.maximum(vs.beta[..., npx.newaxis], 1e-16))
        vs.eke_len = npx.maximum(settings.eke_lmin, npx.minimum(settings.eke_cross * vs.L_rossby[..., npx.newaxis], settings.eke_crhin * vs.L_rhines))
        vs.K_gm = npx.minimum(settings.eke_k_max, settings.eke_c_k * vs.eke_len * vs.sqrteke)
    else:
        '\n        use fixed GM diffusivity\n        '
        vs.K_gm = update(vs.K_gm, at[...], vs.get('control_K_gm_0', settings.K_gm_0))
    if settings.enable_eke and settings.enable_eke_isopycnal_diffusion:
        vs.K_iso = update(vs.K_iso, at[...], vs.K_gm)
    else:
        vs.K_iso = update(vs.K_iso, at[...], vs.get('control_K_iso_0', settings.K_iso_0))
    vs.K_iso = npx.where(vs.itt >= observed_iteration, vs.K_gm, vs.K_iso)
    if not settings.enable_eke:
        return KernelOutput(K_gm=vs.K_gm, K_iso=vs.K_iso)
    return KernelOutput(L_rossby=vs.L_rossby, L_rhines=vs.L_rhines, eke_len=vs.eke_len, sqrteke=vs.sqrteke, K_gm=vs.K_gm, K_iso=vs.K_iso)
