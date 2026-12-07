def capped_flux(temperature, raw_heat, raw_salt, thickness, dt):
    """Limit cooling to sensible heat above the original freezing threshold."""
    cold = raw_heat < 0
    capacity = np.maximum(temperature - LD(-1.8), 0) * thickness / dt
    denominator = np.where(cold, -raw_heat, LD(1))
    fraction = np.where(cold, np.clip(capacity / denominator, 0, 1), 1)
    return (fraction * raw_heat, fraction * raw_salt, fraction)

@veros_kernel
def set_forcing_kernel(state):
    vs = state.variables
    settings = state.settings
    year_in_seconds = 360 * 86400.0
    (n1, f1), (n2, f2) = veros.tools.get_periodic_interval(vs.time, year_in_seconds, year_in_seconds / 12.0, 12)
    vs.surface_taux = f1 * vs.taux[:, :, n1] + f2 * vs.taux[:, :, n2]
    vs.surface_tauy = f1 * vs.tauy[:, :, n1] + f2 * vs.tauy[:, :, n2]
    if settings.enable_tke:
        vs.forc_tke_surface = update(vs.forc_tke_surface, at[1:-1, 1:-1], safe_sqrt((0.5 * (vs.surface_taux[1:-1, 1:-1] + vs.surface_taux[:-2, 1:-1]) / settings.rho_0) ** 2 + (0.5 * (vs.surface_tauy[1:-1, 1:-1] + vs.surface_tauy[1:-1, :-2]) / settings.rho_0) ** 2) ** 1.5)
    cp_0 = 3991.86795711963
    sst = f1 * vs.sst_clim[:, :, n1] + f2 * vs.sst_clim[:, :, n2]
    qnec = f1 * vs.qnec[:, :, n1] + f2 * vs.qnec[:, :, n2]
    qnet = f1 * vs.qnet[:, :, n1] + f2 * vs.qnet[:, :, n2]
    vs.forc_temp_surface = (qnet + qnec * (sst - vs.temp[:, :, -1, vs.tau])) * vs.maskT[:, :, -1] / cp_0 / settings.rho_0
    t_rest = 30 * 86400.0
    sss = f1 * vs.sss_clim[:, :, n1] + f2 * vs.sss_clim[:, :, n2]
    vs.forc_salt_surface = 1.0 / t_rest * (sss - vs.salt[:, :, -1, vs.tau]) * vs.maskT[:, :, -1] * vs.dzt[-1]
    vs.forc_temp_surface, vs.forc_salt_surface, fraction = capped_flux(vs.temp[:, :, -1, vs.tau], vs.forc_temp_surface, vs.forc_salt_surface, vs.dzt[-1], settings.dt_tracer)
    output = dict(surface_taux=vs.surface_taux, surface_tauy=vs.surface_tauy, forc_temp_surface=vs.forc_temp_surface, forc_salt_surface=vs.forc_salt_surface)
    if settings.enable_tke:
        output['forc_tke_surface'] = vs.forc_tke_surface
    return KernelOutput(**output)
