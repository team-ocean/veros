@veros_routine(supports_compilation=True)
def _step_dynamics(self, state):
    from veros.core import idemix, eke, tke, momentum, thermodynamics, advection, utilities
    vs = state.variables
    settings = state.settings
    with state.timers['main']:
        with state.timers['thermodynamics']:
            thermodynamics.thermodynamics(state)
        if settings.enable_eke or settings.enable_tke or settings.enable_idemix:
            with state.timers['advection']:
                advection.calculate_velocity_on_wgrid(state)
        with state.timers['eke']:
            if state.settings.enable_eke:
                eke.integrate_eke(state)
        with state.timers['idemix']:
            if state.settings.enable_idemix:
                idemix.integrate_idemix(state)
        with state.timers['tke']:
            if state.settings.enable_tke:
                tke.integrate_tke(state)
        with state.timers['boundary_exchange']:
            vs.u = utilities.enforce_boundaries(vs.u, settings.enable_cyclic_x)
            vs.v = utilities.enforce_boundaries(vs.v, settings.enable_cyclic_x)
            if settings.enable_tke:
                vs.tke = utilities.enforce_boundaries(vs.tke, settings.enable_cyclic_x)
            if settings.enable_eke:
                vs.eke = utilities.enforce_boundaries(vs.eke, settings.enable_cyclic_x)
            if settings.enable_idemix:
                vs.E_iw = utilities.enforce_boundaries(vs.E_iw, settings.enable_cyclic_x)
        with state.timers['momentum']:
            momentum.vertical_velocity(state)
    with state.timers['plugins']:
        for plugin in self._plugin_interfaces:
            with state.timers[plugin.name]:
                plugin.run_entrypoint(state)
    vs.itt = vs.itt + 1
    vs.time = vs.time + settings.dt_tracer
    self.after_timestep(state)
