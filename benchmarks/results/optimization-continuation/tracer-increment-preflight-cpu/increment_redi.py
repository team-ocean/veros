@veros_kernel
def _calc_implicit_part(state, tr):
    vs = state.variables
    settings = state.settings
    thickness = geometry.cell_thickness(state)[2:-2, 2:-2]
    _, water_mask, edge_mask = utilities.create_water_masks(vs.kbot[2:-2, 2:-2], settings.nz)
    a_tri = allocate(state.dimensions, ('xt', 'yt', 'zt'))[2:-2, 2:-2]
    b_tri = allocate(state.dimensions, ('xt', 'yt', 'zt'))[2:-2, 2:-2]
    c_tri = allocate(state.dimensions, ('xt', 'yt', 'zt'))[2:-2, 2:-2]
    delta = allocate(state.dimensions, ('xt', 'yt', 'zt'))[2:-2, 2:-2]
    delta = update(delta, at[:, :, :-1], settings.dt_tracer / vs.dzw[npx.newaxis, npx.newaxis, :-1] * vs.K_33[2:-2, 2:-2, :-1])
    delta = update(delta, at[:, :, -1], 0.0)
    a_tri = update(a_tri, at[:, :, 1:], -delta[:, :, :-1] / thickness[:, :, 1:])
    b_tri = update(b_tri, at[:, :, 1:-1], 1 + (delta[:, :, 1:-1] + delta[:, :, :-2]) / thickness[:, :, 1:-1])
    b_tri = update(b_tri, at[:, :, -1], 1 + delta[:, :, -2] / thickness[:, :, -1])
    b_tri_edge = 1 + delta[:, :, :] / thickness
    c_tri = update(c_tri, at[:, :, :-1], -delta[:, :, :-1] / thickness[:, :, :-1])
    sol = utilities.solve_implicit(a_tri, b_tri, c_tri, increment_rhs(tr[2:-2, 2:-2, :, vs.taup1], delta, thickness, water_mask), water_mask, b_edge=b_tri_edge, edge_mask=edge_mask)
    implicit_part = npx.where(water_mask, tr[2:-2, 2:-2, :, vs.taup1] + sol, tr[2:-2, 2:-2, :, vs.taup1])
    return implicit_part
