@veros_routine(supports_compilation=True)
def _step_dynamics(self, state):
    from veros.core import idemix, eke, tke, momentum, thermodynamics, advection, utilities
    vs = state.variables
    settings = state.settings
    with state.timers['main']:
        with state.timers['forcing']:
            self.set_forcing(state)
            vs.update(getattr(state, '_forcing_inputs', {}))
        if state.settings.enable_idemix:
            with state.timers['idemix']:
                vs.update(idemix.set_idemix_parameter(state))
        with state.timers['eke']:
            eke.set_eke_diffusivities(state)
        with state.timers['tke']:
            tke.set_tke_diffusivities(state)
        with state.timers['momentum']:
            momentum.momentum(state)
