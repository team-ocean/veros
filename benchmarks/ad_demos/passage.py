"""Native geometry preflight for a finite two-reservoir passage study."""

import math


NX, NY, NZ = 12, 12, 16
WIDTH_M, LAYER_M = 10_000.0, 50.0
RIDGE = NX // 2
GAP = slice(4, 8)


def geometry(depth_m, *, realized=False):
    """Build independent native masks and metrics for a bounded ridge opening.

    Whole-cell realization chooses the nearest interface, choosing the shallower
    one at a tie. It does not promise equal excavated volume. Continuous bottom
    cells retain at least ten percent of their nominal thickness.
    """
    import numpy as np
    from veros.state import get_default_state
    from veros.core.numerics import calc_grid, calc_topo, calc_initial_conditions
    from veros.core.geometry import bathymetry_geometry
    from veros.core.operators import numpy as npx, update, at

    if not math.isfinite(depth_m) or not 0 <= depth_m <= 300:
        raise ValueError("Passage depth must be finite and within [0, 300] meters")
    if realized:
        interfaces = np.arange(7) * LAYER_M
        depth_m = float(interfaces[np.argmin(abs(interfaces - depth_m))])
    layers = math.ceil(depth_m / LAYER_M)
    if layers and depth_m - (layers - 1) * LAYER_M < 0.1 * LAYER_M:
        raise ValueError("Continuous opening requires at least a ten-percent bottom cell")

    state = get_default_state()
    with state.settings.unlock():
        settings = state.settings
        settings.nx, settings.ny, settings.nz = NX, NY, NZ
        settings.coord_degree = settings.enable_cyclic_x = False
        settings.enable_partial_cells = True
        settings.enable_streamfunction = settings.enable_conserve_energy = False
        settings.enable_tke = settings.enable_eke = settings.enable_idemix = False
        settings.eq_of_state_type = 1
        settings.kappaH_0, settings.kappaM_0 = 1e-4, 1e-3
        settings.dt_mom = settings.dt_tracer = 300.0
    state.initialize_variables()
    with state.variables.unlock():
        vs = state.variables
        vs.dxt = npx.full_like(vs.dxt, WIDTH_M)
        vs.dyt = npx.full_like(vs.dyt, WIDTH_M)
        vs.dzt = npx.full_like(vs.dzt, LAYER_M)
        calc_grid(state)
        vs.kbot = update(vs.kbot, at[2:-2, 2:-2], 1)
        vs.kbot = update(vs.kbot, at[RIDGE + 2, 2:-2], 0)
        if layers:
            vs.kbot = update(vs.kbot, at[RIDGE + 2, GAP.start + 2 : GAP.stop + 2], NZ - layers + 1)
        calc_topo(state)
        depths = update(vs.ht, at[RIDGE + 2, GAP.start + 2 : GAP.stop + 2], depth_m)
        vs.update(bathymetry_geometry(state, depths))
        vs.temp = (10 + 0.002 * vs.zt[None, None, :, None]) * npx.broadcast_to(vs.maskT[..., None], vs.temp.shape)
        vs.salt = 35 * npx.broadcast_to(vs.maskT[..., None], vs.salt.shape)
        calc_initial_conditions(state)
    return state


def surface_components(state):
    """Count wet components using the actual native open U/V faces."""
    import numpy as np

    vs = state.variables
    wet = np.asarray(vs.maskT[2:-2, 2:-2, -1], dtype=bool)
    east = np.asarray(vs.hu[2:-2, 2:-2]) > 0
    north = np.asarray(vs.hv[2:-2, 2:-2]) > 0
    remaining = set(map(tuple, np.argwhere(wet)))
    count = 0
    while remaining:
        count += 1
        stack = [remaining.pop()]
        while stack:
            x, y = stack.pop()
            for target, connected in (
                ((x + 1, y), x + 1 < NX and east[x, y]),
                ((x - 1, y), x > 0 and east[x - 1, y]),
                ((x, y + 1), y + 1 < NY and north[x, y]),
                ((x, y - 1), y > 0 and north[x, y - 1]),
            ):
                if connected and target in remaining:
                    remaining.remove(target)
                    stack.append(target)
    return count


def section_area(state, *, downstream=False):
    """Return occupied U-face areas at either entrance in square meters."""
    vs = state.variables
    i = RIDGE + 2 if downstream else RIDGE + 1
    return vs.dyt[2:-2, None] * vs.dzt[None, :] * vs.hfacU[i, 2:-2]


def exchange_components(velocity, area):
    """Separate eastward, westward and net transport, in cubic meters/second.

    The smaller directional transport measures the paired exchange. At rest it
    vanishes. With a net throughflow it excludes the unmatched one-way transport.
    Its min/max operations require explicit derivative treatment at zero or ties.
    """
    from veros.core.operators import numpy as npx

    eastward = npx.sum(npx.maximum(velocity, 0) * area)
    westward = npx.sum(npx.maximum(-velocity, 0) * area)
    return dict(
        eastward=eastward,
        westward=westward,
        net=eastward - westward,
        paired_exchange=npx.minimum(eastward, westward),
    )
