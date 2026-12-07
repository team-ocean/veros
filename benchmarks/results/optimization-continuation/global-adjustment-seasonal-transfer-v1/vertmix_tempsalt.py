@veros_kernel
def vertmix_tempsalt(state):
    """
    vertical mixing of temperature and salinity
    """
    vs = state.variables
    settings = state.settings
    thickness = cell_thickness(state)[2:-2, 2:-2]
    jax.debug.callback(record, dict(T=vs.temp[2:-2, 2:-2, :, vs.taup1], S=vs.salt[2:-2, 2:-2, :, vs.taup1], kappaH=vs.kappaH[2:-2, 2:-2], tracer_width=thickness, dzw=vs.dzw, zw=vs.zw, flux_T=vs.forc_temp_surface[2:-2, 2:-2], flux_S=vs.forc_salt_surface[2:-2, 2:-2]))
    vs.dtemp_vmix = update(vs.dtemp_vmix, at[...], vs.temp[:, :, :, vs.taup1])
    vs.dsalt_vmix = update(vs.dsalt_vmix, at[...], vs.salt[:, :, :, vs.taup1])
    a_tri = allocate(state.dimensions, ('xt', 'yt', 'zt'))[2:-2, 2:-2]
    b_tri = allocate(state.dimensions, ('xt', 'yt', 'zt'))[2:-2, 2:-2]
    c_tri = allocate(state.dimensions, ('xt', 'yt', 'zt'))[2:-2, 2:-2]
    d_tri = allocate(state.dimensions, ('xt', 'yt', 'zt'))[2:-2, 2:-2]
    delta = allocate(state.dimensions, ('xt', 'yt', 'zt'))[2:-2, 2:-2]
    _, water_mask, edge_mask = utilities.create_water_masks(vs.kbot[2:-2, 2:-2], settings.nz)
    delta = update(delta, at[:, :, :-1], settings.dt_tracer / vs.dzw[npx.newaxis, npx.newaxis, :-1] * vs.kappaH[2:-2, 2:-2, :-1])
    delta = update(delta, at[:, :, -1], 0.0)
    a_tri = update(a_tri, at[:, :, 1:], -delta[:, :, :-1] / thickness[:, :, 1:])
    b_tri = update(b_tri, at[:, :, 1:], 1 + (delta[:, :, 1:] + delta[:, :, :-1]) / thickness[:, :, 1:])
    b_tri_edge = 1 + delta / thickness
    c_tri = update(c_tri, at[:, :, :-1], -delta[:, :, :-1] / thickness[:, :, :-1])
    d_tri = vs.temp[2:-2, 2:-2, :, vs.taup1]
    d_tri = update_add(d_tri, at[:, :, -1], settings.dt_tracer * vs.forc_temp_surface[2:-2, 2:-2] / thickness[:, :, -1])
    sol = utilities.solve_implicit(a_tri, b_tri, c_tri, d_tri, water_mask, b_edge=b_tri_edge, edge_mask=edge_mask)
    vs.temp = update(vs.temp, at[2:-2, 2:-2, :, vs.taup1], npx.where(water_mask, sol, vs.temp[2:-2, 2:-2, :, vs.taup1]))
    d_tri = vs.salt[2:-2, 2:-2, :, vs.taup1]
    d_tri = update_add(d_tri, at[:, :, -1], settings.dt_tracer * vs.forc_salt_surface[2:-2, 2:-2] / thickness[:, :, -1])
    sol = utilities.solve_implicit(a_tri, b_tri, c_tri, d_tri, water_mask, b_edge=b_tri_edge, edge_mask=edge_mask)
    vs.salt = update(vs.salt, at[2:-2, 2:-2, :, vs.taup1], npx.where(water_mask, sol, vs.salt[2:-2, 2:-2, :, vs.taup1]))
    vs.dtemp_vmix = (vs.temp[:, :, :, vs.taup1] - vs.dtemp_vmix) / settings.dt_tracer
    vs.dsalt_vmix = (vs.salt[:, :, :, vs.taup1] - vs.dsalt_vmix) / settings.dt_tracer
    '\n    boundary exchange\n    '
    vs.temp = update(vs.temp, at[..., vs.taup1], utilities.enforce_boundaries(vs.temp[..., vs.taup1], settings.enable_cyclic_x))
    vs.salt = update(vs.salt, at[..., vs.taup1], utilities.enforce_boundaries(vs.salt[..., vs.taup1], settings.enable_cyclic_x))
    return KernelOutput(dtemp_vmix=vs.dtemp_vmix, temp=vs.temp, dsalt_vmix=vs.dsalt_vmix, salt=vs.salt)
