"""Joint vertical/resolved energy-import observations at the actual mixing stage."""
def operator_for(carry, incoming=False):
    state=copy.copy(model.state)
    state._variables=copy.copy(carry.variables)
    if incoming:
        with state.variables.unlock():state.variables.tau=carry.variables.taum1
    return transport_generator(state)

def features(endpoint, dt_seconds=SPEC['dt_seconds']):
    vs = endpoint.variables
    r = (slice(2, 4), slice(2, 4))
    sl = (*r, slice(None), vs.tau)
    before_t=vs.temp[sl]-dt_seconds*vs.dtemp_vmix[r]
    before_s=vs.salt[sl]-dt_seconds*vs.dsalt_vmix[r]
    npre=model.state.settings.grav*(1.67e-4*jnp.diff(before_t,axis=-1)-.78e-3*jnp.diff(before_s,axis=-1))/vs.dzw[:-1]
    npre=jnp.concatenate((npre,npre[...,-1:]),axis=-1)
    nmid=.5*(npre+vs.Nsqr[2:4,2:4,:,vs.tau])
    gamma = model.state.settings.c_eps * jnp.sqrt(nmid / 2)
    mean = vs.tke_diss[r] / gamma
    k = vs.kappaM[r]
    width = vs.dzw.at[-1].multiply(0.5)
    flux = model.state.settings.alpha_tke * 0.5 * (k[..., 1:] + k[..., :-1]) * (mean[..., 1:] - mean[..., :-1]) / vs.dzt[1:]
    imported = jnp.zeros_like(mean).at[..., :-1].add(flux / width[:-1]).at[..., 1:].add(-flux / width[1:])
    imported=imported+(operator_for(endpoint,incoming=True)@mean.reshape(16)).reshape(2,2,4)
    dt = dt_seconds
    return jnp.concatenate((vs.temp[sl].ravel(), (vs.salt[sl] - 35).ravel(), (vs.tke[sl] / 1e-06).ravel(), (vs.kappaH[r][..., :-1] / coefficient[..., :-1]).ravel(), vs.u[sl].ravel(), vs.v[sl].ravel(), (dt * vs.K_diss_v[r] / energy).ravel(), (dt * vs.P_diss_v[r] / energy).ravel(), (dt * vs.tke_diss[r] / energy).ravel(), (dt * imported / energy).ravel(), (vs.research_background_energy[r] / bank_ref).ravel(), (vs.research_background_kappa[r][..., :-1] / 2e-05).ravel(), (dt * vs.research_background_work[r] / bank_ref).ravel(), vs.research_background_factor[r].ravel(), (vs.research_boundary_pe_flux[r] / jnp.asarray(boundary_ref)).ravel()))
