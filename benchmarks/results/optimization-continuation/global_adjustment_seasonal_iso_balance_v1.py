"""Reconstruct the native isoneutral flux and finite enthalpy work at the EKE witness."""

import json
import time
from pathlib import Path

import numpy as np
from global_adjustment_boundary_work_v3 import coefficients
from global_adjustment_finite_tracer_budget_v2 import path_enthalpy
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-seasonal-iso-balance-v1"


def load(item):
    return json.loads(checked(item).read_text())


def witness_fluxes(data, index):
    i, j, k = index
    ii, jj = i + 2, j + 2
    old, diffusivity = data["old"], data["local_K"]
    local = old[ii - 1 : ii + 2, jj - 1 : jj + 2]
    result = {}
    for axis, key, other in (
        (0, "x", ("local_Ax", "local_K11", "local_U")),
        (1, "y", ("local_Ay", "local_K22", "local_V")),
    ):
        slopes, diagonal, aperture = (data[name] for name in other)
        for face in (0, 1):
            left = (face, 1) if axis == 0 else (1, face)
            right = (face + 1, 1) if axis == 0 else (1, face + 1)
            cols = left, right
            for layer in (k, k + 1):
                averaged = 0.25 * sum(diffusivity[col][layer] + diffusivity[col][layer - 1] for col in cols)
                dz_part = 0.0
                for side, col in enumerate(cols):
                    for kr in range(2):
                        lower = max(layer + kr - 1, 0)
                        upper = min(layer + kr, local.shape[-1] - 1)
                        dz_part += averaged * slopes[left][layer, side, kr] * (local[col][upper] - local[col][lower])
                val = dz_part / (4 * data["dzt"][layer])
                dl = local[right][layer] - local[left][layer]
                if axis == 0:
                    val += diagonal[left][layer] * dl / (data["cost"][jj] * data["dxu"][ii - 1 + face])
                    observed = data[key][i + face, j, layer]
                else:
                    val += diagonal[left][layer] * dl / data["dyu"][jj - 1 + face]
                    val *= data["cosu"][jj - 1 + face]
                    observed = data[key][i, j + face, layer]
                val *= aperture[left][layer]
                result[f"{key}{face}_{layer}"] = float(val - observed)
    vertical_x, vertical_y = 0.0, 0.0
    for side in range(2):
        for kr in range(2):
            layer = k + kr
            vertical_x += (
                diffusivity[1, 1, k]
                * data["local_Zx"][1, 1, k, side, kr]
                * data["local_U"][side, 1, layer]
                * (local[side + 1, 1, layer] - local[side, 1, layer])
                / data["cost"][jj]
            )
            vertical_y += (
                diffusivity[1, 1, k]
                * data["local_Zy"][1, 1, k, side, kr]
                * data["local_V"][1, side, layer]
                * (local[1, side + 1, layer] - local[1, side, layer])
                * data["cosu"][jj - 1 + side]
            )
    vertical = vertical_x / (4 * data["dxt"][ii]) + vertical_y / (4 * data["dyt"][jj] * data["cost"][jj])
    result["z"] = float(vertical - data["z"][index])
    return result


def transport(data, wet, volume, dt):
    x = data["x"] * data["dyt"][None, 2:-2, None] * data["dzt"]
    y = data["y"] * data["dxt"][2:-2, None, None] * data["dzt"]
    faces = wet[..., :-1] & wet[..., 1:]
    implicit_z = data["K33"][..., :-1] * np.diff(data["post"], axis=-1) / data["dzw"][:-1]
    explicit_z = data["z"][..., :-1]
    z = (explicit_z + np.where(faces, implicit_z, 0)) * data["area"][..., None]
    z = np.pad(z, ((0, 0), (0, 0), (1, 1)))
    rate = np.diff(x, axis=0) + np.diff(y, axis=1) + np.diff(z, axis=2)
    delta = np.where(wet, data["post"] - data["pre"], 0)
    residual = volume * delta - dt * rate
    return (x, y, z), residual


def face_work(flux, derivative):
    # The native diffusive flux has the sign of the tracer gradient.
    x, y, z = flux
    owned = derivative[2:-2, 2:-2]
    east_difference = np.diff(derivative[1:-1, 2:-2], axis=0)
    north_difference = np.diff(derivative[2:-2, 1:-1], axis=1)
    wx = -x * east_difference
    wy = -y * north_difference
    wz = -z[..., 1:-1] * np.diff(owned, axis=2)
    h = 0.5 * (wx[:-1] + wx[1:] + wy[:, :-1] + wy[:, 1:])
    return h, wz


def nominal_w_work(horizontal, vertical, data, wet):
    area = data["area"][..., None]
    dzt, dzw = data["dzt"], data["dzw"]
    nominal = dzw.copy()
    nominal[-1] *= 0.5
    h = horizontal / (area * dzt)
    bottom = data["kbot"]
    edge = wet & (np.arange(wet.shape[-1]) + 1 == bottom[..., None])
    projection = np.zeros_like(h)
    projection[..., :-1] = (h[..., :-1] + h[..., 1:]) / 2
    previous_width = np.concatenate((dzw[:1], dzw[:-2]))
    projection[..., :-1] += 0.5 * h[..., :-1] * previous_width / dzw[:-1] * edge[..., :-1]
    projection[..., -1] = h[..., -1] * np.where(bottom == wet.shape[-1], 2 * dzt[-1] / dzw[-1], 1)
    h_power = np.where(wet, projection * area * nominal, 0)
    z_power = np.pad(vertical, ((0, 0), (0, 0), (0, 1)))
    return h_power, z_power, area * nominal


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    observed = load(spec["observer"])
    options = load(observed["specification"])
    baseline = load(options["seasonal_failure"])
    source_balance = load(options["eke_balance"])
    parent = load(options["preparation"])
    assert observed["status"] == baseline["status"] == "observed_seasonal_transfer_failure"
    assert observed["ordinary_steps"] == baseline["ordinary_steps"] == options["observed_step"]
    for old, new in zip(baseline["steps"], observed["steps"], strict=True):
        assert old["step"] == new["step"] and old.get("failure_gate") == new.get("failure_gate")
    index = tuple(options["witness_owned_index"])
    with (
        np.load(checked(observed["isoneutral_stages"]["iso_temp"]), allow_pickle=False) as t,
        np.load(checked(observed["isoneutral_stages"]["iso_salt"]), allow_pickle=False) as s,
        np.load(checked(baseline["steps"][-1]["arrays"]), allow_pickle=False) as prior,
        np.load(checked(observed["steps"][-1]["arrays"]), allow_pickle=False) as replay,
    ):
        margin = options["sign_margin_m2_s2"]
        np.testing.assert_array_equal(prior["water"], replay["water"])
        wet = replay["water"]
        np.testing.assert_array_equal(wet, t["wet"][2:-2, 2:-2])
        np.testing.assert_array_equal(wet & (prior["eke"] < -margin), wet & (replay["eke"] < -margin))
        replay_defect = float(np.max(np.abs(replay["eke"][wet] - prior["eke"][wet])))
        assert replay_defect < spec["cross_program_absolute_tolerance_m2_s2"]
        result = recover(t, s, replay, parent, options, spec, index, wet)
    expected = source_balance["witnesses"][0]["signed_local_source_increments"]["P_diss_iso_m2_s2"]
    np.testing.assert_allclose(
        result["witness"]["native_charge_m2_s2"], -expected, rtol=spec["cross_observer_work_relative_tolerance"]
    )
    output = dict(
        status="verified_seasonal_isoneutral_work",
        **result,
        cross_program_maximum_eke_difference_m2_s2=replay_defect,
        host_seconds=time.monotonic() - started,
        ordinary_steps=0,
        AD_calls=0,
        specification=specification,
        producer=ref(__file__),
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as stream:
        stream.write(json.dumps(output, indent=2) + "\n")


def recover(t, s, replay, parent, options, spec, index, wet):
    settings = parent["model_settings"]
    dt, rho, grav = settings["dt_tracer"], settings["rho_0"], settings["grav"]
    assert settings["eq_of_state_type"] == 5
    shape = wet.shape
    area = t["area"][..., None]
    volume = area * t["dzt"] * t["hfacT"]
    np.testing.assert_array_equal(volume > 0, wet)
    component_data = list(zip(("temp", "salt"), (t, s), strict=True))
    fluxes, residuals, tracer_errors = {}, {}, {}
    for name, data in component_data:
        local_defects = witness_fluxes(data, index)
        assert max(abs(value) for value in local_defects.values()) <= spec["local_flux_absolute_tolerance"]
        flux, residual = transport(data, wet, volume, dt)
        error = float(np.max(np.abs((residual / area)[wet])))
        assert error <= spec["tracer_residual_tolerance"], error
        fluxes[name], residuals[name] = flux, residual
        tracer_errors[name] = dict(tracer_cell_residual=error, local_flux_defects=local_defects)
    nominal_terms = [face_work(fluxes[name], -grav / rho * data["derivative"]) for name, data in component_data]
    previous_h = sum(term[0] for term in nominal_terms)
    previous_z = sum(term[1] for term in nominal_terms)
    native_h, native_z, work_volume = nominal_w_work(previous_h, previous_z, t, wet)
    modeled = (native_h + native_z) / work_volume
    diagnosed = s["diagnosed"]
    np.testing.assert_allclose(modeled[wet], diagnosed[wet], rtol=2e-12, atol=1e-18)
    eos = coefficients(options["archived_source"], parent["provenance"]["source_sha256"])
    pressure = np.broadcast_to(np.abs(t["zt"]), shape)[wet]
    dH, path_T, path_S = path_enthalpy(t["pre"][wet], s["pre"][wet], t["post"][wet], s["post"][wet], pressure, eos)
    gradients = {}
    for name, values in (("temp", path_T), ("salt", path_S)):
        derivative = np.zeros(shape)
        derivative[wet] = values
        gradients[name] = np.pad(derivative, ((2, 2), (2, 2), (0, 0)), mode="constant")
        gradients[name][:2] = gradients[name][-4:-2]
        gradients[name][-2:] = gradients[name][2:4]
    path_terms = [face_work(fluxes[name], gradients[name]) for name, _ in component_data]
    finite_h = sum(term[0] for term in path_terms)
    finite_z = sum(term[1] for term in path_terms)
    exact_j = float(rho * np.sum(volume[wet] * dH, dtype=np.longdouble))
    face_j = float(rho * dt * (np.sum(finite_h, dtype=np.longdouble) + np.sum(finite_z, dtype=np.longdouble)))
    residual_j = float(
        rho
        * sum(np.sum(gradients[name][2:-2, 2:-2] * residuals[name], dtype=np.longdouble) for name, _ in component_data)
    )
    roundoff_j = exact_j - face_j - residual_j
    assert abs(roundoff_j) <= spec["finite_energy_tolerance_j"], roundoff_j
    finite_w_h, finite_w_z, _ = nominal_w_work(finite_h, finite_z, t, wet)
    occupied_cell_volume = replay["volume"][index]
    scale = dt / occupied_cell_volume
    return dict(
        tracer_errors=tracer_errors,
        total_finite_enthalpy_change_j=exact_j,
        total_finite_face_work_j=face_j,
        tracer_roundoff_work_j=residual_j,
        remaining_global_enthalpy_defect_j=roundoff_j,
        total_finite_work_after_native_w_mapping_j=float(
            rho * dt * np.sum(finite_w_h + finite_w_z, dtype=np.longdouble)
        ),
        maximum_native_work_defect_m2_s3=float(np.max(np.abs((modeled - diagnosed)[wet]))),
        witness=dict(
            owned_index=list(index),
            occupied_cell_volume_m3=float(occupied_cell_volume),
            native_charge_m2_s2=float((native_h + native_z)[index] * scale),
            native_horizontal_charge_m2_s2=float(native_h[index] * scale),
            native_vertical_charge_m2_s2=float(native_z[index] * scale),
            finite_horizontal_charge_m2_s2=float(finite_w_h[index] * scale),
            finite_vertical_charge_m2_s2=float(finite_w_z[index] * scale),
            finite_charge_m2_s2=float((finite_w_h + finite_w_z)[index] * scale),
            diagnostic_charge_j=float(dt * rho * (native_h + native_z)[index]),
            finite_charge_j=float(dt * rho * (finite_w_h + finite_w_z)[index]),
        ),
    )


if __name__ == "__main__":
    main()
