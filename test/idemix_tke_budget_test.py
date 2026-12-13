import numpy as np
import pytest

from veros.core import idemix, thermodynamics, tke
from veros.state import get_default_state


def column_solution(width, rate, face_rate, transported_scale, rhs, dt):
    """Independent finite-volume implicit solve using wave or TKE face transfers."""
    matrix = np.diag(1 + dt * rate)
    for k, transfer in enumerate(face_rate):
        for donor, recipient in ((k, k + 1), (k + 1, k)):
            flux = dt * transfer * transported_scale[donor]
            matrix[donor, donor] += flux / width[donor]
            matrix[recipient, donor] -= flux / width[recipient]
    return np.linalg.solve(matrix, rhs)


@pytest.mark.parametrize("cold_waves", (False, True))
def test_wave_loss_supplies_tke_with_diagnosed_floor(cold_waves):
    state = get_default_state()
    dt = 1800.0
    with state.settings.unlock():
        state.settings.update(
            nx=2,
            ny=2,
            nz=3,
            dt_mom=dt,
            dt_tracer=dt,
            enable_idemix=True,
            enable_tke=True,
            enable_tke_zero_floor=True,
            enable_store_bottom_friction_tke=True,
            kappaM_min=2e-4,
            mxl_min=0.01,
        )
    state.initialize_variables()
    vs, settings = state.variables, state.settings
    width = np.array([12.0, 8.0, 2.0])
    dz_w, dz_t = width * [1, 1, 2], np.array([10.0, 8.0, 4.0])
    c0 = np.array([0.0015, 0.003, 0.004])
    alpha = np.array([0.5, 0.2, 0.3])
    waves = np.zeros(3) if cold_waves else np.array([1e-4, 2e-4, 3e-4])
    turbulence = np.array([0.0, 2e-4, 3e-4])
    buoyancy = np.array([1e-4, 2e-4, 3e-4])
    wind, tide = 3e-8, 2e-8
    shape = vs.maskW.shape
    column = (2, 2, slice(None))
    with vs.unlock():
        vs.dzw, vs.dzt = dz_w, dz_t
        vs.kbot = np.ones(vs.kbot.shape, dtype=np.int32)
        vs.maskW = vs.maskT = np.ones(shape, dtype=bool)
        vs.c0 = np.broadcast_to(c0, shape)
        vs.alpha_c = np.broadcast_to(alpha, shape)
        vs.E_iw = np.broadcast_to(waves[None, None, :, None], vs.E_iw.shape)
        vs.tke = np.broadcast_to(turbulence[None, None, :, None], vs.tke.shape)
        vs.Nsqr = np.broadcast_to(buoyancy[None, None, :, None], vs.Nsqr.shape)
        vs.forc_iw_surface = np.full(vs.forc_iw_surface.shape, wind)
        vs.forc_iw_bottom = np.full(vs.forc_iw_bottom.shape, tide)
    tke.set_tke_diffusivities(state)
    mixing_length = np.asarray(vs.mxl[column])
    raw_viscosity = settings.c_k * mixing_length * np.sqrt(turbulence)
    np.testing.assert_allclose(vs.kappaH[column], raw_viscosity / vs.Prandtlnumber[column], rtol=4e-14)
    assert vs.kappaH[column][0] == 0 and vs.kappaM[column][0] > 0

    wave_rhs = waves + dt * np.array([tide / width[0], 0, wind / width[-1]])
    wave_faces = settings.tau_v * (c0[:-1] + c0[1:]) / (2 * dz_t[1:])
    new_waves = column_solution(width, alpha * waves, wave_faces, c0, wave_rhs, dt)
    wave_loss = alpha * waves * new_waves
    vs.update(idemix.integrate_idemix(state))
    np.testing.assert_allclose(np.asarray(vs.E_iw[column])[..., int(vs.taup1)], new_waves, rtol=4e-14)
    np.testing.assert_allclose(vs.iw_diss[column], wave_loss, rtol=4e-14)
    np.testing.assert_allclose(width @ (new_waves - waves + dt * wave_loss), dt * (wind + tide), rtol=4e-14)

    work = np.asarray(vs.kappaH[column]) * buoyancy
    work[0] = 2e-7
    work[-1] = 4e-7
    with vs.unlock():
        vs.P_diss_v = np.broadcast_to(work, shape)
    viscosity = np.asarray(vs.kappaM[column])
    tke_faces = settings.alpha_tke * (viscosity[:-1] + viscosity[1:]) / (2 * dz_t[1:])
    damping = settings.c_eps * np.sqrt(turbulence) / mixing_length
    raw_energy = column_solution(width, damping, tke_faces, np.ones(3), turbulence + dt * (wave_loss - work), dt)
    expected_floor = np.maximum(-raw_energy, 0)
    assert expected_floor[-1] > 0 and np.any(expected_floor[:-1] > 0)
    tke.integrate_tke(state)
    np.testing.assert_allclose(np.asarray(vs.tke[column])[..., int(vs.taup1)], np.maximum(raw_energy, 0), atol=1e-18)
    np.testing.assert_allclose(vs.tke_floor_work[column][:-1] * dt, expected_floor[:-1], atol=1e-18)
    np.testing.assert_allclose(vs.tke_surf_corr[column[:2]] * dt, width[-1] * expected_floor[-1], atol=1e-18)
    np.testing.assert_allclose(
        width
        @ (
            np.maximum(raw_energy, 0)
            - turbulence
            - expected_floor
            + dt * (np.asarray(vs.tke_diss[column]) + work - wave_loss)
        ),
        0,
        atol=1e-16,
    )


@pytest.mark.parametrize("external_background", (False, True))
def test_prescribed_mixing_work_with_no_available_tke(external_background):
    state = get_default_state()
    dt = 1800.0
    with state.settings.unlock():
        state.settings.update(
            nx=2,
            ny=2,
            nz=3,
            dt_mom=dt,
            dt_tracer=dt,
            eq_of_state_type=1,
            enable_tke=True,
            enable_tke_zero_floor=True,
            enable_external_background_mixing_work=external_background,
            kappaH_min=1e-4,
        )
    state.initialize_variables()
    vs = state.variables
    location = (2, 2)
    centers = np.array([-50.0, -30.0, -10.0])
    with vs.unlock():
        vs.zt = centers
        vs.dzt = vs.dzw = np.full(3, 20.0)
        vs.ht = np.full(vs.ht.shape, 60.0)
        vs.kbot = np.ones(vs.kbot.shape, dtype=np.int32)
        vs.maskW = vs.maskT = np.ones(vs.maskW.shape, dtype=bool)
        vs.temp = np.broadcast_to(np.array([3.0, 6.0, 9.0])[None, None, :, None], vs.temp.shape)
        vs.salt = np.full(vs.salt.shape, 35.0)
        vs.update(thermodynamics.calc_eq_of_state(state, vs.tau))
    tke.set_tke_diffusivities(state)
    with vs.unlock():
        vs.update(thermodynamics.vertmix_tempsalt(state))
        vs.update(thermodynamics.calc_eq_of_state(state, vs.taup1))
        vs.update(thermodynamics.diag_P_diss_v(state))

    density_change = np.asarray(vs.rho[location][..., vs.taup1] - vs.rho[location][..., vs.tau])
    potential_energy_gain = state.settings.grav * 20.0 * centers @ density_change
    assert potential_energy_gain > 0
    tke.integrate_tke(state)

    mass = state.settings.rho_0 * np.array([20.0, 20.0, 10.0])
    floor_energy = dt * (mass @ np.asarray(vs.tke_floor_work[location]))
    if external_background:
        background_energy = dt * (mass @ np.asarray(vs.P_diss_background[location]))
        np.testing.assert_allclose(background_energy, potential_energy_gain, rtol=2e-10)
        assert floor_energy == 0.0
    else:
        np.testing.assert_allclose(floor_energy, potential_energy_gain, rtol=2e-10)
    np.testing.assert_array_equal(np.asarray(vs.tke[location][..., vs.taup1]), 0.0)
