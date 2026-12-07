def dm_taper(sx, iso_slopec, iso_dslope):
    """
    tapering function for isopycnal slopes
    """
    return 0.5 * (1.0 + npx.tanh((-npx.abs(sx) + iso_slopec) / iso_dslope))

def neutral_slope(horizontal, vertical, zero_nonstable=False):
    """Use horizontal mixing where a stable neutral-surface orientation is absent.

    The optional policy retains the zero-slope taper and steep-slope floor.
    Mask operands before division so inactive stencils have zero derivatives.
    Surface quadrature has a prescribed zero vertical gradient.
    """
    denominator = npx.minimum(0.0, vertical) - 1e-20
    if zero_nonstable:
        stable = vertical < 0
        horizontal = npx.where(stable, horizontal, 0.0)
        denominator = npx.where(stable, denominator, -1.0)
    return stable_divide(-horizontal, denominator)

def isoneutral_diffusion_pre(state):
    """
    Isopycnal diffusion for tracer
    following functional formulation by Griffies et al
    Code adopted from MOM2.1
    """
    vs = state.variables
    settings = state.settings
    dTdx = allocate(state.dimensions, ('xt', 'yt', 'zt'))
    dSdx = allocate(state.dimensions, ('xt', 'yt', 'zt'))
    dTdy = allocate(state.dimensions, ('xt', 'yt', 'zt'))
    dSdy = allocate(state.dimensions, ('xt', 'yt', 'zt'))
    dTdz = allocate(state.dimensions, ('xt', 'yt', 'zt'))
    dSdz = allocate(state.dimensions, ('xt', 'yt', 'zt'))
    '\n    drho_dt and drho_ds at centers of T cells\n    '
    drdT = vs.maskT * density.get_drhodT(state, vs.salt[:, :, :, vs.tau], vs.temp[:, :, :, vs.tau], npx.abs(vs.zt))
    drdS = vs.maskT * density.get_drhodS(state, vs.salt[:, :, :, vs.tau], vs.temp[:, :, :, vs.tau], npx.abs(vs.zt))
    '\n    gradients at top face of T cells\n    '
    dTdz = update(dTdz, at[:, :, :-1], vs.maskW[:, :, :-1] * (vs.temp[:, :, 1:, vs.tau] - vs.temp[:, :, :-1, vs.tau]) / vs.dzw[npx.newaxis, npx.newaxis, :-1])
    dSdz = update(dSdz, at[:, :, :-1], vs.maskW[:, :, :-1] * (vs.salt[:, :, 1:, vs.tau] - vs.salt[:, :, :-1, vs.tau]) / vs.dzw[npx.newaxis, npx.newaxis, :-1])
    '\n    gradients at eastern face of T cells\n    '
    dTdx = update(dTdx, at[:-1, :, :], vs.maskU[:-1, :, :] * (vs.temp[1:, :, :, vs.tau] - vs.temp[:-1, :, :, vs.tau]) / (vs.dxu[:-1, npx.newaxis, npx.newaxis] * vs.cost[npx.newaxis, :, npx.newaxis]))
    dSdx = update(dSdx, at[:-1, :, :], vs.maskU[:-1, :, :] * (vs.salt[1:, :, :, vs.tau] - vs.salt[:-1, :, :, vs.tau]) / (vs.dxu[:-1, npx.newaxis, npx.newaxis] * vs.cost[npx.newaxis, :, npx.newaxis]))
    '\n    gradients at northern face of T cells\n    '
    dTdy = update(dTdy, at[:, :-1, :], vs.maskV[:, :-1, :] * (vs.temp[:, 1:, :, vs.tau] - vs.temp[:, :-1, :, vs.tau]) / vs.dyu[npx.newaxis, :-1, npx.newaxis])
    dSdy = update(dSdy, at[:, :-1, :], vs.maskV[:, :-1, :] * (vs.salt[:, 1:, :, vs.tau] - vs.salt[:, :-1, :, vs.tau]) / vs.dyu[npx.newaxis, :-1, npx.newaxis])
    '\n    Compute Ai_ez and K11 on center of east face of T cell.\n    '
    diffloc = allocate(state.dimensions, ('xt', 'yt', 'zt'))
    diffloc = update(diffloc, at[1:-2, 2:-2, 1:], 0.25 * (vs.K_iso[1:-2, 2:-2, 1:] + vs.K_iso[1:-2, 2:-2, :-1] + vs.K_iso[2:-1, 2:-2, 1:] + vs.K_iso[2:-1, 2:-2, :-1]))
    diffloc = update(diffloc, at[1:-2, 2:-2, 0], 0.5 * (vs.K_iso[1:-2, 2:-2, 0] + vs.K_iso[2:-1, 2:-2, 0]))
    sumz = allocate(state.dimensions, ('xt', 'yt', 'zt'))[1:-2, 2:-2]
    for kr in range(2):
        ki = 0 if kr == 1 else 1
        for ip in range(2):
            drodxe = drdT[1 + ip:-2 + ip, 2:-2, ki:] * dTdx[1:-2, 2:-2, ki:] + drdS[1 + ip:-2 + ip, 2:-2, ki:] * dSdx[1:-2, 2:-2, ki:]
            drodze = drdT[1 + ip:-2 + ip, 2:-2, ki:] * dTdz[1 + ip:-2 + ip, 2:-2, :-1 + kr or None] + drdS[1 + ip:-2 + ip, 2:-2, ki:] * dSdz[1 + ip:-2 + ip, 2:-2, :-1 + kr or None]
            sxe = capture_slope(drodxe, drodze, zero_nonstable=settings.enable_neutral_nonstable_zero_slope, wet=vs.maskU[1:-2, 2:-2, ki:])
            taper = dm_taper(sxe, settings.iso_slopec, settings.iso_dslope)
            sumz = update_add(sumz, at[:, :, ki:], vs.dzw[npx.newaxis, npx.newaxis, :-1 + kr or None] * vs.maskU[1:-2, 2:-2, ki:] * capture_maximum(settings.K_iso_steep, diffloc[1:-2, 2:-2, ki:] * taper, wet=vs.maskU[1:-2, 2:-2, ki:]))
            vs.Ai_ez = update(vs.Ai_ez, at[1:-2, 2:-2, ki:, ip, kr], taper * sxe * vs.maskU[1:-2, 2:-2, ki:])
    vs.K_11 = update(vs.K_11, at[1:-2, 2:-2, :], sumz / (4.0 * vs.dzt[npx.newaxis, npx.newaxis, :]))
    '\n    Compute Ai_nz and K_22 on center of north face of T cell.\n    '
    diffloc = update(diffloc, at[...], 0)
    diffloc = update(diffloc, at[2:-2, 1:-2, 1:], 0.25 * (vs.K_iso[2:-2, 1:-2, 1:] + vs.K_iso[2:-2, 1:-2, :-1] + vs.K_iso[2:-2, 2:-1, 1:] + vs.K_iso[2:-2, 2:-1, :-1]))
    diffloc = update(diffloc, at[2:-2, 1:-2, 0], 0.5 * (vs.K_iso[2:-2, 1:-2, 0] + vs.K_iso[2:-2, 2:-1, 0]))
    sumz = allocate(state.dimensions, ('xt', 'yt', 'zt'))[2:-2, 1:-2]
    for kr in range(2):
        ki = 0 if kr == 1 else 1
        for jp in range(2):
            drodyn = drdT[2:-2, 1 + jp:-2 + jp, ki:] * dTdy[2:-2, 1:-2, ki:] + drdS[2:-2, 1 + jp:-2 + jp, ki:] * dSdy[2:-2, 1:-2, ki:]
            drodzn = drdT[2:-2, 1 + jp:-2 + jp, ki:] * dTdz[2:-2, 1 + jp:-2 + jp, :-1 + kr or None] + drdS[2:-2, 1 + jp:-2 + jp, ki:] * dSdz[2:-2, 1 + jp:-2 + jp, :-1 + kr or None]
            syn = capture_slope(drodyn, drodzn, zero_nonstable=settings.enable_neutral_nonstable_zero_slope, wet=vs.maskV[2:-2, 1:-2, ki:])
            taper = dm_taper(syn, settings.iso_slopec, settings.iso_dslope)
            sumz = update_add(sumz, at[:, :, ki:], vs.dzw[npx.newaxis, npx.newaxis, :-1 + kr or None] * vs.maskV[2:-2, 1:-2, ki:] * capture_maximum(settings.K_iso_steep, diffloc[2:-2, 1:-2, ki:] * taper, wet=vs.maskV[2:-2, 1:-2, ki:]))
            vs.Ai_nz = update(vs.Ai_nz, at[2:-2, 1:-2, ki:, jp, kr], taper * syn * vs.maskV[2:-2, 1:-2, ki:])
    vs.K_22 = update(vs.K_22, at[2:-2, 1:-2, :], sumz / (4.0 * vs.dzt[npx.newaxis, npx.newaxis, :]))
    '\n    compute Ai_bx, Ai_by and K33 on top face of T cell.\n    '
    sumx = allocate(state.dimensions, ('xt', 'yt', 'zt'))[2:-2, 2:-2, :-1]
    sumy = allocate(state.dimensions, ('xt', 'yt', 'zt'))[2:-2, 2:-2, :-1]
    for kr in range(2):
        drodzb = drdT[2:-2, 2:-2, kr:-1 + kr or None] * dTdz[2:-2, 2:-2, :-1] + drdS[2:-2, 2:-2, kr:-1 + kr or None] * dSdz[2:-2, 2:-2, :-1]
        for ip in range(2):
            drodxb = drdT[2:-2, 2:-2, kr:-1 + kr or None] * dTdx[1 + ip:-3 + ip, 2:-2, kr:-1 + kr or None] + drdS[2:-2, 2:-2, kr:-1 + kr or None] * dSdx[1 + ip:-3 + ip, 2:-2, kr:-1 + kr or None]
            sxb = capture_slope(drodxb, drodzb, zero_nonstable=settings.enable_neutral_nonstable_zero_slope, wet=vs.maskW[2:-2, 2:-2, :-1])
            taper = dm_taper(sxb, settings.iso_slopec, settings.iso_dslope)
            fraction = vs.hfacU[1 + ip:-3 + ip, 2:-2, kr:-1 + kr or None] if settings.enable_partial_cells else 1.0
            sumx = sumx + vs.dxu[1 + ip:-3 + ip, npx.newaxis, npx.newaxis] * vs.K_iso[2:-2, 2:-2, :-1] * taper * sxb ** 2 * vs.maskW[2:-2, 2:-2, :-1] * fraction
            vs.Ai_bx = update(vs.Ai_bx, at[2:-2, 2:-2, :-1, ip, kr], taper * sxb * vs.maskW[2:-2, 2:-2, :-1])
        for jp in range(2):
            facty = vs.cosu[1 + jp:-3 + jp] * vs.dyu[1 + jp:-3 + jp]
            drodyb = drdT[2:-2, 2:-2, kr:-1 + kr or None] * dTdy[2:-2, 1 + jp:-3 + jp, kr:-1 + kr or None] + drdS[2:-2, 2:-2, kr:-1 + kr or None] * dSdy[2:-2, 1 + jp:-3 + jp, kr:-1 + kr or None]
            syb = capture_slope(drodyb, drodzb, zero_nonstable=settings.enable_neutral_nonstable_zero_slope, wet=vs.maskW[2:-2, 2:-2, :-1])
            taper = dm_taper(syb, settings.iso_slopec, settings.iso_dslope)
            fraction = vs.hfacV[2:-2, 1 + jp:-3 + jp, kr:-1 + kr or None] if settings.enable_partial_cells else 1.0
            sumy = sumy + facty[npx.newaxis, :, npx.newaxis] * vs.K_iso[2:-2, 2:-2, :-1] * taper * syb ** 2 * vs.maskW[2:-2, 2:-2, :-1] * fraction
            vs.Ai_by = update(vs.Ai_by, at[2:-2, 2:-2, :-1, jp, kr], taper * syb * vs.maskW[2:-2, 2:-2, :-1])
    vs.K_33 = update(vs.K_33, at[2:-2, 2:-2, :-1], sumx / (4 * vs.dxt[2:-2, npx.newaxis, npx.newaxis]) + sumy / (4 * vs.dyt[npx.newaxis, 2:-2, npx.newaxis] * vs.cost[npx.newaxis, 2:-2, npx.newaxis]))
    vs.K_33 = update(vs.K_33, at[..., -1], 0.0)
    return KernelOutput(Ai_ez=vs.Ai_ez, Ai_nz=vs.Ai_nz, Ai_bx=vs.Ai_bx, Ai_by=vs.Ai_by, K_11=vs.K_11, K_22=vs.K_22, K_33=vs.K_33)
