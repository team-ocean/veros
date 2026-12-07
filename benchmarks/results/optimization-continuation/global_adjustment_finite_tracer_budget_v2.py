"""Verify native tracer work and locate the first negative TKE in the revised map."""

import json
import time
from pathlib import Path

import numpy as np
from global_adjustment_boundary_work_v3 import coefficients, specific_volume
from numpy.polynomial.legendre import leggauss
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-finite-tracer-budget-v2"


def load(source):
    return json.loads(checked(source).read_text())


def unpack(value, layout, shape):
    fields = {}
    start = 0
    for row in layout:
        end = start + row["coordinates"]
        if row["field"] in ("temp", "salt", "tke", "dtke"):
            fields[row["field"]] = value[start:end].reshape(*shape, 3) * row["physical_scale"]
        start = end
    assert start == value.size
    return fields


def tracer_balance(before, after, surface, width, distance, face_kappa, wet, dt, tolerance):
    upward = -face_kappa * np.diff(after, axis=2) / distance[:-1]
    flux = np.concatenate((np.zeros_like(surface[..., None]), upward, -surface[..., None]), axis=2)
    variation = np.where(wet, after - before, 0)
    residual = width * variation + dt * np.diff(flux, axis=2)
    error = float(np.max(np.abs(residual[wet])))
    assert error <= tolerance, error
    inventory = np.sum(width * variation, axis=2)
    column_error = float(np.max(np.abs((inventory - surface * dt)[wet[..., -1]])))
    assert column_error <= 15 * tolerance, column_error
    return upward, np.where(wet, residual, 0), dict(local=error, column=column_error)


def path_enthalpy(T0, S0, T1, S1, pressure, eos):
    """Evaluate the finite enthalpy change independently of its path derivatives."""
    assert min(T0.min(), T1.min()) > -12
    assert min(S0.min(), S1.min()) > 0.1
    ld = np.longdouble
    nodes, weights = (array.astype(ld) for array in leggauss(32))
    p = pressure[:, None].astype(ld) * (nodes + 1) / 2
    left = specific_volume(S0[:, None].astype(ld), T0[:, None].astype(ld), p, eos)
    right = specific_volume(S1[:, None].astype(ld), T1[:, None].astype(ld), p, eos)
    finite = 1e4 * pressure / 2 * ((right - left) @ weights)

    p_nodes, p_weights = leggauss(24)
    p = pressure[:, None] * (p_nodes + 1) / 2
    path_nodes, path_weights = leggauss(6)
    dT = np.zeros_like(pressure)
    dS = np.zeros_like(pressure)
    step = 1e-24
    for fraction, weight in zip((path_nodes + 1) / 2, path_weights / 2, strict=True):
        temp = (T0 + fraction * (T1 - T0))[:, None]
        salt = (S0 + fraction * (S1 - S0))[:, None]
        dT += weight * (specific_volume(salt, temp + 1j * step, p, eos).imag @ p_weights) / step
        dS += weight * (specific_volume(salt + 1j * step, temp, p, eos).imag @ p_weights) / step
    factor = 1e4 * pressure / 2
    return finite, factor * dT, factor * dS


def enthalpy_ledger(before, after, tracer_terms, wet, phase, settings, eos, spec):
    pressure = np.broadcast_to(np.abs(phase["zt"]), wet.shape)[wet]
    dH, t_path, s_path = path_enthalpy(
        before["T"][wet], before["S"][wet], after["temp"][wet], after["salt"][wet], pressure, eos
    )
    dT, dS = np.zeros(wet.shape), np.zeros(wet.shape)
    dT[wet], dS[wet] = t_path, s_path
    exact = np.zeros(wet.shape, dtype=np.longdouble)
    exact[wet] = dH
    factor = settings["rho_0"] * phase["area_t"][2:-2, 2:-2]
    dt = settings["dt_tracer"]
    (temp_flux, temp_residual, _), (salt_flux, salt_residual, _) = tracer_terms
    interior = np.sum(np.diff(dT, axis=2) * temp_flux + np.diff(dS, axis=2) * salt_flux, axis=2) * dt * factor
    boundary = (dT[..., -1] * before["flux_T"] + dS[..., -1] * before["flux_S"]) * dt * factor
    change = np.sum(before["tracer_width"] * exact, axis=2) * factor
    defect = change - interior - boundary
    tolerance = spec["enthalpy_absolute_tolerance_j"] + spec["enthalpy_relative_tolerance"] * (
        np.abs(interior) + np.abs(boundary)
    )
    tracer_residual_work = np.sum(dT * temp_residual + dS * salt_residual, axis=2) * factor
    quadrature_defect = defect - tracer_residual_work
    assert np.all(np.abs(quadrature_defect) <= tolerance), float(np.max(np.abs(quadrature_defect) / tolerance))
    return dict(
        interior=interior,
        boundary=boundary,
        change=change,
        full_defect=defect,
        tracer_residual_work=tracer_residual_work,
        quadrature_defect=quadrature_defect,
        columns_outside_combined_tolerance=int(np.count_nonzero(np.abs(defect) > tolerance)),
    )


def tke_checks(before, native, old, updated, settings, spec):
    assert settings["enable_partial_cells"] and settings["enable_eke"]
    assert not settings["enable_idemix"] and not settings["enable_store_cabbeling_heat"]
    assert not settings["enable_tke_positive_diffusion"]
    wet = native["water"]
    mask = wet & ~native["edge"]
    width = native["occupied_width"]
    raw = native["sol"]
    volume_work = native["P_diss_v"].copy()
    volume_work[..., -1] = 0
    forcing = (
        native["K_diss_v"]
        - native["P_diss_adv"]
        - volume_work
        - native["P_diss_nonlin"]
        + native["K_diss_bot"]
        + native["eke_diss_iw"]
        + native["eke_diss_tke"]
    )
    dt = settings["dt_mom"]
    rhs = native["input_tke"] + dt * forcing * native["nominal_width"] / width
    rhs[..., -1] += dt * native["forc_tke_surface"] / width[..., -1]
    np.testing.assert_allclose(rhs[wet], native["rhs"][wet], rtol=2e-13, atol=1e-15)
    left = np.where(native["edge"], native["b_edge"], native["b"]) * raw
    left[..., 1:] += np.where(mask[..., 1:], native["a"][..., 1:] * raw[..., :-1], 0)
    left[..., :-1] += np.where(wet[..., 1:] & wet[..., :-1], native["c"][..., :-1] * raw[..., 1:], 0)
    np.testing.assert_allclose(left[wet], rhs[wet], rtol=2e-13, atol=1e-15)
    damping = dt * settings["c_eps"] * native["sqrttke"] / native["mwave"]
    inventory_defect = np.sum(np.where(wet, width * ((1 + damping) * raw - rhs), 0), axis=2)
    assert np.max(np.abs(inventory_defect)) < 1e-10
    assert settings["enable_tke_superbee_advection"]
    assert not settings["enable_tke_hor_diffusion"] and not settings["enable_tke_upwind_advection"]
    pre_advection = raw.copy()
    pre_advection[..., -1] = np.maximum(0, pre_advection[..., -1])
    final = updated["tke"][..., 0]
    step = settings["dt_tracer"]
    eps = settings["AB_eps"]
    tendency = updated["dtke"][..., 1]
    increment = step * ((1.5 + eps) * tendency - (0.5 + eps) * old["dtke"][..., 1])
    np.testing.assert_allclose(final[wet], (pre_advection + increment)[wet], rtol=2e-13, atol=1e-15)
    euler = pre_advection + step * tendency
    cold = ~np.any(wet & (native["input_tke"] > 0), axis=2) & wet[..., -1]
    assert np.all(before["kappaH"][wet & cold[..., None]] == 0)
    margin = spec["sign_margin_m2_s2"]
    return dict(
        raw=raw,
        final=final,
        euler=euler,
        cold=cold,
        wet=wet,
        maximum_column_equation_inventory_defect_m3_s2=float(np.max(np.abs(inventory_defect))),
        raw_negative=wet & (raw < -margin),
        final_negative=wet & (final < -margin),
        euler_negative=wet & (euler < -margin),
    )


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    checked(spec["eos_producer"])
    checked(spec["prior_verifier_log"])
    run = load(spec["candidate"])
    checked(run["producer"])
    assert run["status"] == "measured_native_diffusivity_candidate" and run["ordinary_steps"] == 1
    prep = load(spec["preparation"])
    settings = prep["model_settings"]
    assert settings["eq_of_state_type"] == 5
    shape = tuple(settings[key] for key in ("nx", "ny", "nz"))
    proof = load(spec["work_witness"])
    old_obs = load(load(spec["projected_replay"])["report"])
    layout_ref = next(
        item for item in prep["parents"] if Path(item["path"]).name == "global-seasonal-residual-fields.json"
    )
    layout = load(layout_ref)["fields"]
    with np.load(checked(run["mapped"]), allow_pickle=False) as archive:
        after = unpack(archive["value"], layout, shape)
    with np.load(checked(old_obs["projected_map"]), allow_pickle=False) as archive:
        baseline = unpack(archive["value"], layout, shape)
    with np.load(checked(prep["samples"][-1]["packed_state"]), allow_pickle=False) as archive:
        old = unpack(archive["state"], layout, shape)
    with (
        np.load(checked(run["tracer"]), allow_pickle=False) as inputs,
        np.load(checked(run["tke"]), allow_pickle=False) as native,
        np.load(checked(spec["phase_arrays"]), allow_pickle=False) as phase,
    ):
        wet = phase["maskT"][2:-2, 2:-2]
        np.testing.assert_array_equal(native["water"], wet)
        np.testing.assert_array_equal(inputs["dzw"], phase["dzw"])
        kappa = inputs["kappaH"][..., :-1]
        profile = (0.8 + 1.05 / settings["pi"] * np.arctan((-inputs["zw"][:-1] - 2500) / 222.2)) * 1e-4
        floor = np.maximum(settings["kappaH_min"], profile)
        shared = wet[..., :-1] & wet[..., 1:]
        tracer_errors, tracer_terms = {}, {}
        for lane, diffusivity, field in (("baseline", np.maximum(kappa, floor), baseline), ("candidate", kappa, after)):
            terms = [
                tracer_balance(
                    inputs[label],
                    field[name][..., 0],
                    inputs[f"flux_{label}"],
                    inputs["tracer_width"],
                    inputs["dzw"],
                    np.where(shared, diffusivity, 0),
                    wet,
                    settings["dt_tracer"],
                    spec["tracer_cell_residual_tolerance"],
                )
                for label, name in (("T", "temp"), ("S", "salt"))
            ]
            tracer_errors[lane] = dict(zip(("temp", "salt"), (t[2] for t in terms), strict=True))
            tracer_terms[lane] = terms
        eos = coefficients(spec["archived_source"], prep["provenance"]["source_sha256"])
        e0 = enthalpy_ledger(
            inputs,
            {key: baseline[key][..., 0] for key in ("temp", "salt")},
            tracer_terms["baseline"],
            wet,
            phase,
            settings,
            eos,
            spec,
        )
        e1 = enthalpy_ledger(
            inputs,
            {key: after[key][..., 0] for key in ("temp", "salt")},
            tracer_terms["candidate"],
            wet,
            phase,
            settings,
            eos,
            spec,
        )
        checks = tke_checks(inputs, native, old, after, settings, spec)
        area = phase["area_t"][2:-2, 2:-2]
        diagnosed_boundary = native["P_diss_v"][..., -1] * inputs["dzw"][-1] / 2 * area * settings["rho_0"]
        rows = []
        for pair in proof["pairs"]:
            previous = pair["deficit"]
            index = tuple(previous["owned_index"])
            assert checks["cold"][index] and e1["interior"][index] == 0
            m = wet[index]
            assert not checks["raw_negative"][index].any()
            rows.append(
                dict(
                    owned_index=list(index),
                    baseline_interior_enthalpy_work_j=float(e0["interior"][index]),
                    candidate_interior_enthalpy_work_j=float(e1["interior"][index]),
                    candidate_external_boundary_enthalpy_j=float(e1["boundary"][index]),
                    candidate_finite_enthalpy_change_j=float(e1["change"][index]),
                    candidate_finite_enthalpy_defect_j=float(e1["full_defect"][index]),
                    candidate_endpoint_boundary_work_per_tracer_step_j=float(
                        diagnosed_boundary[index] * settings["dt_tracer"]
                    ),
                    candidate_endpoint_boundary_work_per_momentum_step_j=float(
                        diagnosed_boundary[index] * settings["dt_mom"]
                    ),
                    frozen_rhs_minimum_tke_m2_s2=previous["lanes"]["surface_external_and_no_interior_mixing_work"][
                        "minimum_raw_tke_m2_s2"
                    ],
                    actual_raw_minimum_tke_m2_s2=float(checks["raw"][index][m].min()),
                    actual_end_minimum_tke_m2_s2=float(checks["final"][index][m].min()),
                    reconstructed_euler_minimum_tke_m2_s2=float(checks["euler"][index][m].min()),
                )
            )
    cases = {
        label: dict(
            negative_levels=int(checks[label].sum()),
            empty_input_column_levels=int((checks[label] & checks["cold"][..., None]).sum()),
        )
        for label in ("raw_negative", "final_negative", "euler_negative")
    }
    cases["adams_bashforth_only"] = int((checks["final_negative"] & ~checks["euler_negative"]).sum())
    cases["euler_only"] = int((checks["euler_negative"] & ~checks["final_negative"]).sum())
    cases["both_updates"] = int((checks["final_negative"] & checks["euler_negative"]).sum())
    report = dict(
        status="verified_native_diffusivity_scope",
        ordinary_steps_in_verifier=0,
        AD_calls=0,
        clocks_seconds=dict(tracer=settings["dt_tracer"], tke=settings["dt_mom"]),
        scope="One archived phase-zero native map and an independent tracer work partition. The two native clocks differ, so the finite tracer enthalpy ledger is distinct from energy charged over the TKE update.",
        tracer_errors=tracer_errors,
        enthalpy={
            name: dict(
                maximum_finite_enthalpy_defect_j=float(np.max(np.abs(ledger["full_defect"]))),
                maximum_tracer_residual_work_j=float(np.max(np.abs(ledger["tracer_residual_work"]))),
                maximum_quadrature_defect_j=float(np.max(np.abs(ledger["quadrature_defect"]))),
                columns_outside_combined_tolerance=ledger["columns_outside_combined_tolerance"],
            )
            for name, ledger in (("baseline", e0), ("candidate", e1))
        },
        maximum_tke_column_equation_inventory_defect_m3_s2=checks["maximum_column_equation_inventory_defect_m3_s2"],
        tke_sign_counts=cases,
        seven_witnesses=rows,
        host_seconds=time.monotonic() - started,
        specification=specification,
        producer=ref(__file__),
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
