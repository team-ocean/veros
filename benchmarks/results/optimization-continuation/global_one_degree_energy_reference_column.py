import numpy as np
import argparse
import json
from pathlib import Path

from veros.pyom_compat import load_pyom, pyom_from_state

from veros.core import idemix, tke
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


def compare_column(cold_waves, reference, report):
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
    with settings.unlock():
        settings.enable_tke_zero_floor = False
        pyom_from_state(state, reference, ignore_attrs=["tke_floor_work"], init_streamfunction=False)
        settings.enable_tke_zero_floor = True
    column_reference = reference.tke_module
    reference.set_tke_diffusivities()
    tke.set_tke_diffusivities(state)
    np.testing.assert_allclose(vs.kappaH[column], reference.main_module.kappah[column], rtol=4e-14)
    np.testing.assert_allclose(vs.kappaM[column], reference.main_module.kappam[column], rtol=4e-14)
    report["max_diffusivity_difference"] = float(np.max(np.abs(vs.kappaH[column] - reference.main_module.kappah[column])))
    mixing_length = np.asarray(vs.mxl[column])
    raw_viscosity = settings.c_k * mixing_length * np.sqrt(turbulence)
    np.testing.assert_allclose(vs.kappaH[column], raw_viscosity / vs.Prandtlnumber[column], rtol=4e-14)
    assert vs.kappaH[column][0] == 0 and vs.kappaM[column][0] > 0

    wave_rhs = waves + dt * np.array([tide / width[0], 0, wind / width[-1]])
    wave_faces = settings.tau_v * (c0[:-1] + c0[1:]) / (2 * dz_t[1:])
    new_waves = column_solution(width, alpha * waves, wave_faces, c0, wave_rhs, dt)
    wave_loss = alpha * waves * new_waves
    reference.integrate_idemix()
    wave_reference = reference.idemix_module
    output_slot = int(vs.taup1)
    pyom_waves = wave_reference.e_iw[column][..., output_slot].copy()
    pyom_wave_loss = wave_reference.iw_diss[column].copy()
    vs.update(idemix.integrate_idemix(state))
    np.testing.assert_allclose(pyom_waves, new_waves, rtol=4e-14)
    np.testing.assert_allclose(pyom_wave_loss, wave_loss, rtol=4e-14)
    report["max_wave_energy_difference"] = float(np.max(np.abs(pyom_waves - new_waves)))
    report["max_wave_loss_difference"] = float(np.max(np.abs(pyom_wave_loss - wave_loss)))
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
    reference.main_module.p_diss_v = np.broadcast_to(work, shape)
    reference.integrate_tke()
    raw_pyom = column_reference.tke[column][..., output_slot].copy()
    tke.integrate_tke(state)
    actual_tke = np.asarray(vs.tke[column])[..., output_slot]
    np.testing.assert_allclose(np.maximum(raw_pyom, 0), actual_tke, atol=1e-18)
    np.testing.assert_allclose(np.maximum(-raw_pyom[:-1], 0) / dt, vs.tke_floor_work[column][:-1], atol=1e-20)
    np.testing.assert_allclose(column_reference.tke_surf_corr[column[:2]], vs.tke_surf_corr[column[:2]], atol=1e-20)
    report["max_tke_difference_after_floor"] = float(np.max(np.abs(np.maximum(raw_pyom, 0) - actual_tke)))
    report["max_positive_wave_loss"] = float(np.max(pyom_wave_loss))
    report["column_pyom_before_interior_floor"] = raw_pyom.tolist()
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare the closed Veros column with vendored PyOM 2.3.1")
    parser.add_argument("pyom_library")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--cold", action="store_true")
    args = parser.parse_args()
    report = dict(cold_waves=args.cold, backend="numpy")
    compare_column(args.cold, load_pyom(args.pyom_library), report)
    args.destination.write_text(json.dumps(report, indent=2) + "\n")
