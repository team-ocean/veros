"""Experimental coupled-rate energy policy for the unsheared native tile.

This process-local research helper is limited to the stable, flat, linear-EOS
fixture. It does not modify Veros sources or establish a production policy.
"""
from copy import copy
import hashlib
from pathlib import Path


def reference(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def install(iterations=32):
    import jax
    import jax.numpy as jnp
    from veros import KernelOutput, veros_kernel
    from veros.core import density, thermodynamics, tke, utilities
    from veros.core.operators import at, numpy as npx, update

    assert iterations == 32
    original_mix = thermodynamics.vertmix_tempsalt

    def phi(q):
        safe = npx.where(q == 0, 1., q)
        return npx.where(q == 0, 1., -npx.expm1(-safe) / safe)

    @veros_kernel
    def coupled_vertmix(state):
        vs, settings = state.variables, state.settings
        assert settings.nx == settings.ny == 2
        assert settings.eq_of_state_type == 1 and not settings.enable_partial_cells
        assert settings.dt_mom == settings.dt_tracer and settings.kappaH_min == 0
        assert not settings.enable_kappaH_profile
        nominal = vs.kappaH
        energy = vs.tke[..., vs.tau]
        gamma = settings.c_eps * vs.sqrttke / vs.mxl
        dt = settings.dt_tracer
        interior = (slice(2, -2), slice(2, -2), slice(None, -1))

        def trial(factor):
            full = npx.ones_like(nominal)
            full = update(full, at[2:-2, 2:-2, :-1], factor)
            full = utilities.enforce_boundaries(full, True)
            local = copy(state)
            local._variables = copy(vs)
            with local.variables.unlock():
                local.variables.kappaH = nominal * full
            out = original_mix(local)
            temp = out.temp[..., vs.taup1]
            salt = out.salt[..., vs.taup1]
            rho = density.get_rho(local, salt, temp, npx.abs(vs.zt))
            coef = -settings.grav / settings.rho_0 / vs.dzw[:-1] * vs.maskW[..., :-1]
            buoyancy = coef * (density.get_rho(local, salt[..., 1:], temp[..., 1:], npx.abs(vs.zt[:-1])) - rho[..., :-1])
            safe_energy = npx.where(energy[..., :-1] > 0, energy[..., :-1], 1.)
            rate = gamma[..., :-1] + nominal[..., :-1] * buoyancy / safe_energy
            return out, full, rate

        def residual(factor):
            _, _, rate = trial(factor)
            return factor - phi(dt * rate[2:-2, 2:-2, :])

        guess = npx.ones_like(nominal[interior])

        def fixed_point(function, initial):
            return jax.lax.fori_loop(0, iterations, lambda _, x: x - function(x), initial)

        def tangent_solve(linear, rhs):
            shape = rhs.shape
            flat = lambda value: linear(value.reshape(shape)).reshape(-1)
            jacobian = jax.lax.map(flat, jnp.eye(rhs.size, dtype=rhs.dtype)).T
            return jnp.linalg.solve(jacobian, rhs.reshape(-1)).reshape(shape)

        root = jax.lax.custom_root(residual, guess, fixed_point, tangent_solve)
        out, full, _ = trial(root)
        return KernelOutput(**dict(out._asdict(), kappaH=nominal * full))

    @veros_kernel
    def coupled_banks(state):
        vs, settings = state.variables, state.settings
        assert settings.alpha_tke == 0 and not settings.enable_tke_hor_diffusion
        assert not settings.enable_tke_superbee_advection and not settings.enable_tke_upwind_advection
        dt = settings.dt_mom
        energy = vs.tke[..., vs.tau]
        gamma = settings.c_eps * vs.sqrttke / vs.mxl
        nominal = vs.kappaM / vs.Prandtlnumber
        safe_energy = npx.where(energy > 0, energy, 1.)
        mixing_rate = nominal * vs.Nsqr[..., vs.taup1] / safe_energy
        mixing_rate = update(mixing_rate, at[..., -1], 0.)
        q = dt * (gamma + mixing_rate)
        remaining = energy * npx.exp(-q)
        dissipation = gamma * energy * phi(q)
        values = update(vs.tke, at[..., vs.taup1], npx.where(vs.maskW, remaining, vs.tke[..., vs.taup1]))
        return KernelOutput(tke=values, tke_diss=dissipation, tke_surf_corr=npx.zeros_like(vs.tke_surf_corr))

    thermodynamics.vertmix_tempsalt = coupled_vertmix
    tke.integrate_tke_kernel = coupled_banks
    return dict(helper=reference(__file__), original_sources=[reference(thermodynamics.__file__), reference(tke.__file__)],
                fixed_point_iterations=iterations, production_sources_changed=False,
                scope='Unsheared stable flat linear-EOS native research tile only; root residual and physical budgets must be verified independently.')
