"""Matched physical initial-value problems for passage AD and refinement."""

import math

from .passage import GAP, LAYER_M, NX, NY, NZ, RIDGE, WIDTH_M, exchange_components


def initial_tracers(variables, *, contrast_k=1.0, vertical_gradient=0.002):
    """Average one physical T/S field over the actual occupied cells.

    The reservoirs have contrast -0.5/+0.5 K and the ridge opening has zero
    anomaly. The vertical temperature is linear in physical height. Designs
    describe distinct fixed basins, with their declared initial water volume;
    this is not an inventory-redistribution model of an excavation event.
    """
    from veros.core.operators import numpy as npx

    vs = variables
    thickness = vs.dzt * vs.hfacT
    top = -vs.ht[..., None] + npx.cumsum(thickness, axis=2)
    center = top - 0.5 * thickness
    anomaly = npx.where(vs.xt < RIDGE * WIDTH_M, -0.5, npx.where(vs.xt >= (RIDGE + 1) * WIDTH_M, 0.5, 0))
    temperature = (10 + contrast_k * anomaly[:, None, None] + vertical_gradient * center) * vs.maskT
    return dict(
        temp=npx.broadcast_to(temperature[..., None], vs.temp.shape),
        salt=35 * npx.broadcast_to(vs.maskT[..., None], vs.salt.shape),
    )


def simulation(depth_m=175.0, *, refinement=1, time_refinement=None, contrast_k=1.0, vertical_gradient=0.002):
    """Build aligned native partial/whole-cell realizations of one passage.

    Refinements divide all physical widths, including ridge thickness, aperture
    width and vertical spacing. A 175 m opening is partial at 50 m layers and
    exactly whole at 25 m layers. Initial column inventories agree physically.
    """
    from veros import VerosSetup, veros_routine
    from veros.core.operators import numpy as npx, update, at
    from veros.core.geometry import bathymetry_geometry

    if refinement not in (1, 2, 4):
        raise ValueError("Passage response supports refinements 1, 2 and 4")
    time_refinement = refinement if time_refinement is None else time_refinement
    if time_refinement not in (1, 2, 4):
        raise ValueError("Use time refinement 1, 2 or 4")
    if not math.isfinite(depth_m) or not 0 < depth_m <= 300:
        raise ValueError("Passage response depth must be positive and at most 300 m")
    layer = LAYER_M / refinement
    layers = math.ceil(depth_m / layer)
    if depth_m - (layers - 1) * layer < 0.1 * layer:
        raise ValueError("Opening requires at least a ten-percent bottom fraction")
    r = refinement

    class Passage(VerosSetup):
        @veros_routine
        def set_parameter(self, state):
            settings = state.settings
            settings.identifier = "two_reservoir_passage_response_v2"
            settings.nx, settings.ny, settings.nz = NX * r, NY * r, NZ * r
            settings.dt_mom = settings.dt_tracer = 300.0 / time_refinement
            settings.runlen = 4 * 3600.0
            settings.coord_degree = settings.enable_cyclic_x = False
            settings.x_origin = settings.y_origin = WIDTH_M / r
            settings.enable_streamfunction = settings.enable_conserve_energy = False
            settings.enable_partial_cells = True
            settings.enable_tke = settings.enable_eke = settings.enable_idemix = False
            settings.enable_implicit_vert_friction = True
            settings.eq_of_state_type = 1
            settings.kappaH_0, settings.kappaM_0 = 1e-4, 1e-3

        @veros_routine
        def set_grid(self, state):
            vs = state.variables
            vs.dxt, vs.dyt = npx.full_like(vs.dxt, WIDTH_M / r), npx.full_like(vs.dyt, WIDTH_M / r)
            vs.dzt = npx.full_like(vs.dzt, layer)

        @veros_routine
        def set_coriolis(self, state):
            pass

        @veros_routine
        def set_topography(self, state):
            vs = state.variables
            vs.kbot = update(vs.kbot, at[2:-2, 2:-2], 1)
            vs.kbot = update(vs.kbot, at[RIDGE * r + 2 : (RIDGE + 1) * r + 2, 2:-2], 0)
            vs.kbot = update(
                vs.kbot,
                at[RIDGE * r + 2 : (RIDGE + 1) * r + 2, GAP.start * r + 2 : GAP.stop * r + 2],
                NZ * r - layers + 1,
            )

        @veros_routine
        def set_initial_conditions(self, state):
            vs = state.variables
            depth = update(
                vs.ht, at[RIDGE * r + 2 : (RIDGE + 1) * r + 2, GAP.start * r + 2 : GAP.stop * r + 2], depth_m
            )
            vs.update(bathymetry_geometry(state, depth))
            vs.update(initial_tracers(vs, contrast_k=contrast_k, vertical_gradient=vertical_gradient))

        @veros_routine(supports_compilation=True)
        def set_forcing(self, state):
            pass

        @veros_routine
        def set_diagnostics(self, state):
            for diagnostic in state.diagnostics.values():
                diagnostic.output_frequency = diagnostic.sampling_frequency = None

        @veros_routine(supports_compilation=True)
        def after_timestep(self, state):
            pass

    model = Passage()
    model.setup()
    return model


def controlled(prepared, original, depth_m, *, contrast_k=1.0, vertical_gradient=0.002):
    """Change depth within native topology, then initialize the same physical field."""
    import jax.numpy as jnp
    from veros.core.numerics import calc_initial_conditions_kernel
    from veros.routines import tracing_context

    vs = original.variables
    aperture = (
        (vs.xt[2:-2, None] >= RIDGE * WIDTH_M)
        & (vs.xt[2:-2, None] < (RIDGE + 1) * WIDTH_M)
        & (vs.yt[None, 2:-2] >= GAP.start * WIDTH_M)
        & (vs.yt[None, 2:-2] < GAP.stop * WIDTH_M)
    )
    depth = jnp.where(aperture, depth_m, vs.ht[2:-2, 2:-2])
    carry = prepared.with_bathymetry(original, depth)
    carry = prepared.replace_variables(
        carry, **initial_tracers(carry.variables, contrast_k=contrast_k, vertical_gradient=vertical_gradient)
    )
    state = prepared._make_state(carry.variables)
    with tracing_context(), state.variables.unlock():
        state.variables.update(calc_initial_conditions_kernel(state))
    return carry._replace(variables=state.variables)


def diagnostics(variables, *, refinement=1, dt_seconds=300.0, gravity=9.81, previous_pressure=None):
    """Return entrance transports and west-reservoir storage rate, all in Sv.

    Supply the pre-step pressure for the first step, whose solver initializes
    every pressure history slot with the new pressure.
    """
    from veros.core.operators import numpy as npx

    vs = variables
    entrance = RIDGE * refinement + 1
    area = vs.dyt[2:-2, None] * vs.dzt * vs.hfacU[entrance, 2:-2]
    flow = exchange_components(vs.u[entrance, 2:-2, :, vs.tau], area)
    west = (slice(2, RIDGE * refinement + 2), slice(2, -2))
    previous_pressure = vs.psi[..., vs.taum1] if previous_pressure is None else previous_pressure
    storage = npx.sum(
        vs.area_t[west]
        * vs.maskT[west + (-1,)]
        * (vs.psi[west + (vs.tau,)] - previous_pressure[west])
        / gravity
        / dt_seconds
    )
    return npx.stack((flow["eastward"], flow["westward"], flow["net"], flow["paired_exchange"], storage)) / 1e6
