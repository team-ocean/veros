def balanced_surface_flux(flux, eligible, area):
    """Redistribute over the eligible surface with zero interior area integral."""
    weights = update(update(update(update(area * eligible, at[:2], 0), at[-2:], 0), at[:, :2], 0), at[:, -2:], 0)
    mean = jnp.sum(flux * weights) / jnp.maximum(jnp.sum(weights), 1)
    return jnp.where(eligible, flux - mean, 0)

class ReferenceSimulation(Setup):

    @veros_routine(supports_compilation=True)
    def set_forcing(self, state):
        vs = state.variables
        time = vs.time
        if case.response == 'equilibrium':
            vs.time = jnp.zeros_like(time)
        super().set_forcing(state)
        phase = 2 * jnp.pi * vs.time / YEAR
        seasonal = jnp.cos(phase)
        vs.time = time
        heat = (vs.research_heat_mean + seasonal * vs.research_heat_seasonal) * vs.maskT[..., -1]
        salt = (vs.research_salt_mean + seasonal * vs.research_salt_seasonal) * vs.maskT[..., -1]
        if config['setup'] == 'global_4deg':
            eligible = vs.maskT[..., -1] & (vs.temp[..., -1, vs.tau] >= -1.8)
            heat = balanced_surface_flux(heat, eligible, vs.area_t)
            salt = balanced_surface_flux(salt, eligible, vs.area_t)
        vs.forc_temp_surface = vs.forc_temp_surface + heat / (CP * state.settings.rho_0)
        vs.forc_salt_surface = vs.forc_salt_surface + salt
        vs.surface_taux = vs.surface_taux + (vs.research_wind_mean + seasonal * vs.research_wind_seasonal) * vs.maskU[..., -1]
        if state.settings.enable_tke:
            taux = 0.5 * (vs.surface_taux[1:-1, 1:-1] + vs.surface_taux[:-2, 1:-1])
            tauy = 0.5 * (vs.surface_tauy[1:-1, 1:-1] + vs.surface_tauy[1:-1, :-2])
            vs.forc_tke_surface = vs.forc_tke_surface.at[1:-1, 1:-1].set(safe_sqrt((taux / state.settings.rho_0) ** 2 + (tauy / state.settings.rho_0) ** 2) ** 1.5)
        vs.research_heat_input += state.settings.dt_tracer * jnp.sum(heat[2:-2, 2:-2] * vs.area_t[2:-2, 2:-2])
        vs.research_salt_input += state.settings.dt_tracer * jnp.sum(salt[2:-2, 2:-2] * vs.area_t[2:-2, 2:-2])

class ReferenceObservation:

    @staticmethod
    def fraction(variables, grid):
        name = 'hfac' + grid
        return getattr(variables, name) if name in variables else getattr(variables, 'mask' + grid)

    @staticmethod
    def volume(carry):
        vs = carry.variables
        return vs.area_t[2:-2, 2:-2, None] * vs.dzt[None, None, :] * ResearchOcean.fraction(vs, 'T')[2:-2, 2:-2]

    @staticmethod
    def upper_fraction(variables, fraction):
        thickness = variables.dzt * fraction
        top = variables.zt + variables.dzt / 2
        return jnp.clip(top + 1000, 0, thickness) / jnp.maximum(thickness, 1e-20)

    def observe(self, carry):
        vs = carry.variables
        volume = self.volume(carry)
        temperature, salinity = (vs.temp[..., vs.tau], vs.salt[..., vs.tau])
        features = []
        for region in (self.north, self.south):
            weights = volume * region[..., None]
            denominator = jnp.maximum(jnp.sum(weights, axis=(0, 1)), 1)
            for tracer in (temperature, salinity):
                features.append(jnp.sum(tracer[2:-2, 2:-2] * weights, axis=(0, 1)) / denominator)
        upper = self.upper_fraction(vs, self.fraction(vs, 'T')[2:-2, 2:-2])
        heat = CP * self.sim.state.settings.rho_0 * jnp.sum(temperature[2:-2, 2:-2] * volume * self.north[..., None] * upper)
        section = self.section
        face_area = vs.dxt[2:-2, None] * vs.cosu[section] * vs.dzt * self.fraction(vs, 'V')[2:-2, section]
        volume_flux = vs.v[2:-2, section, :, vs.tau] * face_area
        if self.sim.state.settings.enable_skew_diffusion:
            b = vs.B1_gm[2:-2, section]
            volume_flux += jnp.concatenate((b[:, :1], jnp.diff(b, axis=-1)), axis=-1) * (vs.dxt[2:-2, None] * vs.cosu[section] * vs.maskV[2:-2, section])
        face_temp = 0.5 * (temperature[2:-2, section] + temperature[2:-2, section + 1])
        heat_transport = CP * self.sim.state.settings.rho_0 * jnp.sum(volume_flux * face_temp * self.atlantic[:, None])
        upper_v = self.upper_fraction(vs, self.fraction(vs, 'V')[2:-2, section])
        amoc = -jnp.sum(volume_flux * (1 - upper_v) * self.atlantic[:, None])
        drake_area = vs.dyt[2:-2, None] * vs.dzt * self.fraction(vs, 'U')[self.drake, 2:-2]
        acc = jnp.sum(vs.u[self.drake, 2:-2, :, vs.tau] * drake_area * self.drake_latitudes[:, None])
        return jnp.concatenate((*features, jnp.stack((heat, heat_transport, acc, amoc)))) / self.observation_scales
