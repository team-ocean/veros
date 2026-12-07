@veros_routine
def set_tke_diffusivities(state):
    vs = state.variables
    settings = state.settings
    if settings.enable_tke:
        tke_diff_out = set_tke_diffusivities_kernel(state)
        vs.update(tke_diff_out)
    else:
        vs.kappaM = update(vs.kappaM, at[...], vs.get('control_kappaM_0', settings.kappaM_0))
        vs.kappaH = npx.where(baseline_convective_masks[vs.itt - baseline_initial_iteration], 1.0, vs.get('control_kappaH_0', settings.kappaH_0))
