@veros_routine
def set_tke_diffusivities(state):
    vs = state.variables
    settings = state.settings
    if settings.enable_tke:
        tke_diff_out = set_tke_diffusivities_kernel(state)
        vs.update(tke_diff_out)
    else:
        vs.kappaM = update(vs.kappaM, at[...], vs.get('control_kappaM_0', settings.kappaM_0))
        vs.kappaH = npx.where(update(vs.Nsqr[..., vs.tau] < 0.0, at[2:-2, 2:-2, :-1], npx.where(archived_wet_interfaces, archived_schedule[vs.itt], vs.Nsqr[2:-2, 2:-2, :-1, vs.tau] < 0.0)), 1.0, vs.get('control_kappaH_0', settings.kappaH_0))
