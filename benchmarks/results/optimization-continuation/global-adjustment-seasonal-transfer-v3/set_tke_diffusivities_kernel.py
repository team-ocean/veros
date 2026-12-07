@veros_kernel
def set_tke_diffusivities_kernel(state):
    """
    set vertical diffusivities based on TKE model
    """
    vs = state.variables
    settings = state.settings
    Rinumber = allocate(state.dimensions, ('xt', 'yt', 'zt'))
    vs.sqrttke = safe_sqrt(npx.maximum(0.0, vs.tke[:, :, :, vs.tau]))
    '\n    calculate buoyancy length scale\n    '
    vs.mxl = npx.sqrt(2) * vs.sqrttke / npx.sqrt(npx.maximum(1e-12, vs.Nsqr[:, :, :, vs.tau])) * vs.maskW
    '\n    apply limits for mixing length\n    '
    if settings.tke_mxl_choice == 1:
        '\n        bounded by the distance to surface/bottom\n        '
        vs.mxl = npx.minimum(npx.minimum(vs.mxl, -vs.zw[npx.newaxis, npx.newaxis, :] + vs.dzw[npx.newaxis, npx.newaxis, :] * 0.5), vs.ht[:, :, npx.newaxis] + vs.zw[npx.newaxis, npx.newaxis, :])
        vs.mxl = npx.maximum(vs.mxl, settings.mxl_min)
    elif settings.tke_mxl_choice == 2:
        '\n        bound length scale as in mitgcm/OPA code\n        '
        nz = state.dimensions['zt']

        def backwards_pass(kinv, mxl):
            k = nz - kinv - 1
            return update(mxl, at[:, :, k], npx.minimum(mxl[:, :, k], mxl[:, :, k + 1] + vs.dzt[k + 1]))
        vs.mxl = for_loop(1, nz, backwards_pass, vs.mxl)
        vs.mxl = update(vs.mxl, at[:, :, -1], npx.minimum(vs.mxl[:, :, -1], settings.mxl_min + vs.dzt[-1]))

        def forwards_pass(k, mxl):
            return update(mxl, at[:, :, k], npx.minimum(mxl[:, :, k], mxl[:, :, k - 1] + vs.dzt[k]))
        vs.mxl = for_loop(1, nz, forwards_pass, vs.mxl)
        vs.mxl = npx.maximum(vs.mxl, settings.mxl_min)
    else:
        raise ValueError('unknown mixing length choice in tke_mxl_choice')
    '\n    calculate viscosity and diffusivity based on Prandtl number\n    '
    vs.K_diss_v = utilities.enforce_boundaries(vs.K_diss_v, settings.enable_cyclic_x)
    vs.kappaM = update(vs.kappaM, at[...], npx.minimum(settings.kappaM_max, settings.c_k * vs.mxl * vs.sqrttke))
    Rinumber = update(Rinumber, at[...], vs.Nsqr[:, :, :, vs.tau] / npx.maximum(vs.K_diss_v / npx.maximum(1e-12, vs.kappaM), 1e-12))
    if settings.enable_idemix:
        Rinumber = update(Rinumber, at[...], npx.minimum(Rinumber, vs.kappaM * vs.Nsqr[:, :, :, vs.tau] / npx.maximum(1e-12, vs.alpha_c * vs.E_iw[:, :, :, vs.tau] ** 2)))
    if settings.enable_Prandtl_tke:
        vs.Prandtlnumber = npx.maximum(1.0, npx.minimum(10, 6.6 * Rinumber))
    else:
        vs.Prandtlnumber = update(vs.Prandtlnumber, at[...], settings.Prandtl_tke0)
    vs.kappaH = vs.kappaM / vs.Prandtlnumber
    vs.kappaM = npx.maximum(settings.kappaM_min, vs.kappaM)
    return KernelOutput(sqrttke=vs.sqrttke, mxl=vs.mxl, kappaM=vs.kappaM, kappaH=vs.kappaH, Prandtlnumber=vs.Prandtlnumber, K_diss_v=vs.K_diss_v)
