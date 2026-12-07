def simulation(depth_m=175.0, *, refinement=1, time_refinement=None, contrast_k=1.0, vertical_gradient=0.002, vertical_refinement=None):
    """Build aligned native partial/whole-cell realizations of one passage.

    Refinements divide all physical widths, including ridge thickness, aperture
    width and vertical spacing. A 175 m opening is partial at 50 m layers and
    exactly whole at 25 m layers. Initial column inventories agree physically.
    """
    from veros import VerosSetup, veros_routine
    from veros.core.operators import numpy as npx, update, at
    from veros.core.geometry import bathymetry_geometry
    if refinement not in (1, 2, 4):
        raise ValueError('Passage response supports refinements 1, 2 and 4')
    time_refinement = refinement if time_refinement is None else time_refinement
    if time_refinement not in (1, 2, 4):
        raise ValueError('Use time refinement 1, 2 or 4')
    if not math.isfinite(depth_m) or not 0 < depth_m <= 300:
        raise ValueError('Passage response depth must be positive and at most 300 m')
    if vertical_refinement is None:
        vertical_refinement = refinement
    if vertical_refinement not in (1, 2, 4):
        raise ValueError('Use vertical refinement 1, 2 or 4')
    assert depth_m == 155 and vertical_refinement == 2
    layers = 31
    layer_thicknesses = (5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5)
    r = refinement
    ry = 2

    class Passage(VerosSetup):

        @veros_routine
        def set_parameter(self, state):
            settings = state.settings
            settings.identifier = 'two_reservoir_passage_response_v2'
            settings.nx, settings.ny, settings.nz = (NX * r, NY * ry, len(layer_thicknesses))
            settings.dt_mom = settings.dt_tracer = 300.0 / time_refinement
            settings.runlen = 4 * 3600.0
            settings.coord_degree = settings.enable_cyclic_x = False
            settings.x_origin, settings.y_origin = (WIDTH_M / r, WIDTH_M / ry)
            settings.enable_streamfunction = settings.enable_conserve_energy = False
            settings.enable_partial_cells = True
            settings.enable_tke = settings.enable_eke = settings.enable_idemix = False
            settings.enable_implicit_vert_friction = True
            settings.eq_of_state_type = 1
            settings.kappaH_0, settings.kappaM_0 = (0.0001, 0.001)
            from veros.variables import Variable
            state.var_meta['passage_pressure_density_fixed'] = Variable('Prescribed pressure density anomaly', ('xt', 'yt', 'zt'), 'kg/m^3', time_dependent=False, write_to_restart=False)

        @veros_routine
        def set_grid(self, state):
            vs = state.variables
            vs.dxt, vs.dyt = (npx.full_like(vs.dxt, WIDTH_M / r), npx.full_like(vs.dyt, WIDTH_M / ry))
            vs.dzt = npx.asarray(layer_thicknesses, dtype=vs.dzt.dtype)

        @veros_routine
        def set_coriolis(self, state):
            pass

        @veros_routine
        def set_topography(self, state):
            vs = state.variables
            vs.kbot = update(vs.kbot, at[2:-2, 2:-2], 1)
            vs.kbot = update(vs.kbot, at[RIDGE * r + 2:(RIDGE + 1) * r + 2, 2:-2], 0)
            vs.kbot = update(vs.kbot, at[RIDGE * r + 2:(RIDGE + 1) * r + 2, GAP.start * ry + 2:GAP.stop * ry + 2], len(layer_thicknesses) - layers + 1)

        @veros_routine
        def set_initial_conditions(self, state):
            vs = state.variables
            depth = update(vs.ht, at[RIDGE * r + 2:(RIDGE + 1) * r + 2, GAP.start * ry + 2:GAP.stop * ry + 2], depth_m)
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
