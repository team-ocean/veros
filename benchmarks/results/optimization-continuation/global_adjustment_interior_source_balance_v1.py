"""Reconstruct the archived TKE source partition and fixed-source columns."""

import json
from pathlib import Path
import time

import numpy as np

from global_adjustment_boundary_work_v3 import coefficients, enthalpy_derivatives, specific_volume, tracers
from global_adjustment_surface_debit_v1 import exact_tridiagonal
from passage_prescribed_density_runtime_v1 import checked, ref


ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-interior-source-balance-v1"


def load(source):
    return json.loads(checked(source).read_text())


def prescribed_work(spec, data, i, settings, phase, final, eos, index, active):
    """Use the declared diffusivity floor and the archived tracer outputs."""
    pressure = np.abs(phase["zt"][active])
    dzt = data["dzt"]
    zw = np.r_[0, np.cumsum(dzt[1:])]
    zw -= zw[-1]
    distance = phase["dzw"][active][:-1]
    profile = (0.8 + 1.05 / settings["pi"] * np.arctan((-zw[active][:-1] - 2500) / 222.2)) * 1e-4
    kappa = np.maximum(settings["kappaH_min"], profile)
    temp = final["temp"][*index, active, 0]
    salt = final["salt"][*index, active, 0]
    assert np.all(temp > -12) and np.all(salt > 0.1)
    diff_rho = 1 / specific_volume(salt[1:], temp[1:], pressure[:-1], eos) - 1 / specific_volume(
        salt[:-1], temp[:-1], pressure[:-1], eos
    )
    stratification = -settings["grav"] / settings["rho_0"] * diff_rho / distance
    vertical = kappa * stratification
    np.testing.assert_allclose(
        vertical, data["P_diss_v"][i, active][:-1], rtol=spec["eos_work_rtol"], atol=spec["eos_work_atol_m2_s3"]
    )

    def derivatives(order):
        return np.asarray(
            [enthalpy_derivatives(s, t, p, eos, order) for s, t, p in zip(salt, temp, pressure, strict=True)]
        )

    response = derivatives(24)
    np.testing.assert_allclose(response, derivatives(48), rtol=2e-10, atol=1e-12)
    gradients = np.stack((np.diff(temp), np.diff(salt)), axis=1)
    total = -kappa * np.sum(np.diff(response, axis=0) * gradients, axis=1) / distance**2
    native_total = (data["P_diss_v"][i, active] + data["P_diss_nonlin"][i, active])[:-1]
    np.testing.assert_allclose(total, native_total, rtol=spec["eos_work_rtol"], atol=spec["eos_work_atol_m2_s3"])
    return dict(
        vertical_maximum_error_m2_s3=float(np.max(np.abs(vertical - data["P_diss_v"][i, active][:-1]))),
        combined_maximum_error_m2_s3=float(np.max(np.abs(total - native_total))),
        prescribed_diffusivity_m2_s=kappa.tolist(),
        independently_reconstructed_interior_work_m2_s3=total.tolist(),
    )


def partition(data, i, settings, area, margin):
    active = data["water"][i]
    levels = np.flatnonzero(active)
    assert levels[-1] == len(active) - 1
    np.testing.assert_array_equal(np.flatnonzero(data["edge"][i]), levels[:1])
    width = data["width"][i, active]
    nominal = data["nominal_width"][i, active]
    below = data["a"][i, levels[1:]]
    above = data["c"][i, levels[:-1]]
    diagonal = np.where(data["edge"][i], data["b_edge"][i], data["b"][i])[active]
    matrix = np.diag(diagonal) + np.diag(below, -1) + np.diag(above, 1)
    dt = settings["dt_mom"]
    mass = settings["rho_0"] * area * width
    scale = dt * nominal / width
    damp = dt * settings["c_eps"] * data["sqrttke"][i, active] / data["mxl"][i, active]
    np.testing.assert_allclose(width @ matrix, width * (1 + damp), rtol=2e-13, atol=1e-14)
    assert np.all(below <= 0) and np.all(above <= 0) and np.all(diagonal > 0)
    assert np.all(matrix.sum(axis=1) > 0)

    forcing = {
        label: sign * scale * data[field][i, active]
        for label, field, sign in (
            ("vertical_friction", "K_diss_v", 1),
            ("bottom_friction", "K_diss_bot", 1),
            ("advective_work", "P_diss_adv", -1),
            ("vertical_conversion", "P_diss_v", -1),
            ("nonlinear_eos", "P_diss_nonlin", -1),
            ("eke_direct", "eke_diss_tke", 1),
            ("eke_via_wave_shortcut", "eke_diss_iw", 1),
        )
    }
    np.testing.assert_allclose(sum(forcing.values()), scale * data["forcing"][i, active], rtol=2e-13, atol=1e-16)
    tracer_surface = np.zeros_like(width)
    tracer_surface[-1] = forcing["vertical_conversion"][-1]
    forcing["vertical_conversion"][-1] = 0
    assert forcing["nonlinear_eos"][-1] == 0
    forcing["surface_tracer"] = tracer_surface
    mechanical_surface = np.zeros_like(width)
    mechanical_surface[-1] = dt * data["surface_forcing"][i] / width[-1]
    forcing["surface_mechanical"] = mechanical_surface
    incoming = data["input_tke"][i, active]
    rhs = incoming + sum(forcing.values())
    np.testing.assert_allclose(rhs, data["rhs"][i, active], rtol=2e-13, atol=1e-16)
    surface_external = rhs - tracer_surface
    no_internal_mixing_work = surface_external - forcing["vertical_conversion"] - forcing["nonlinear_eos"]
    cold_wave_and_advective_routing = no_internal_mixing_work - (
        forcing["eke_via_wave_shortcut"] + forcing["bottom_friction"] + forcing["advective_work"]
    )

    lanes = {}
    for label, trial in (
        ("archived", rhs),
        ("surface_external", surface_external),
        ("surface_external_and_no_interior_mixing_work", no_internal_mixing_work),
        ("that_plus_cold_wave_and_advective_routing", cold_wave_and_advective_routing),
    ):
        solved = np.asarray(exact_tridiagonal(below, diagonal, above, trial), dtype=float)
        np.testing.assert_allclose(np.linalg.solve(matrix, trial), solved, rtol=2e-13, atol=1e-16)
        if label == "archived":
            np.testing.assert_allclose(solved, data["solution"][i, active], rtol=2e-13, atol=1e-16)
        budget = float(mass @ trial)
        slack = float(mass.sum() * margin)
        lanes[label] = dict(
            rhs_equivalent_j=budget,
            budget_sign=1 if budget > slack else -1 if budget < -slack else 0,
            minimum_raw_tke_m2_s2=float(solved.min()),
            negative_raw_levels=int(np.count_nonzero(solved < -margin)),
        )
    return dict(
        wet_levels=levels.tolist(),
        incoming_tke_j=float(mass @ incoming),
        signed_sources_j={name: float(mass @ value) for name, value in forcing.items()},
        signed_sources_m2_s2={name: value.tolist() for name, value in forcing.items()},
        lanes=lanes,
    ), active


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    replay = load(spec["source_replay"])
    assert replay["status"] == "verified_cpu_source_observations" and replay["ordinary_steps"] == 1
    prep = load(spec["preparation"])
    settings = prep["model_settings"]
    assert (
        settings["enable_kappaH_profile"]
        and not settings["enable_store_cabbeling_heat"]
        and not settings["enable_idemix"]
    )
    layout = next(item for item in prep["parents"] if Path(item["path"]).name == "global-seasonal-residual-fields.json")
    projected = load(load(spec["projected_replay"])["report"])
    eos = coefficients(spec["archived_source"], prep["provenance"]["source_sha256"])
    columns = [tuple(position) for position in replay["columns"]]
    earlier = load(spec["boundary_rerouting_bound"])
    prior_bounds = {tuple(row["owned_index"]): row["revised_rhs_upper_bound_j"] for row in earlier["still_certified"]}
    with (
        np.load(checked(spec["phase_arrays"]), allow_pickle=False) as phase,
        np.load(checked(projected["projected_map"]), allow_pickle=False) as mapped,
        np.load(checked(replay["payload"]), allow_pickle=False) as data,
    ):
        shape = tuple(settings[key] for key in ("nx", "ny", "nz"))
        final = tracers(mapped["value"], load(layout)["fields"], shape)
        analyses = []
        for pair in replay["pairs"]:
            row = {}
            for label, position in (("deficit", pair["deficit"]), ("control", pair["positive_stock_control"])):
                index = tuple(position)
                i = columns.index(index)
                item, active = partition(
                    data, i, settings, phase["area_t"][index[0] + 2, index[1] + 2], spec["sign_margin_m2_s2"]
                )
                if label == "deficit":
                    assert item["incoming_tke_j"] == 0
                    assert item["lanes"]["surface_external"]["rhs_equivalent_j"] <= prior_bounds[index]
                    item["independent_prescribed_work"] = prescribed_work(
                        spec, data, i, settings, phase, final, eos, index, active
                    )
                    item["prior_surface_external_rhs_upper_bound_j"] = prior_bounds[index]
                else:
                    assert item["incoming_tke_j"] > 0
                row[label] = dict(owned_index=position, **item)
            analyses.append(row)

    lanes = (
        "archived",
        "surface_external",
        "surface_external_and_no_interior_mixing_work",
        "that_plus_cold_wave_and_advective_routing",
    )
    report = dict(
        status="verified_interior_source_balance",
        pairs=analyses,
        negative_rhs_counts={
            label: {lane: sum(pair[label]["lanes"][lane]["budget_sign"] < 0 for pair in analyses) for lane in lanes}
            for label in ("deficit", "control")
        },
        negative_raw_tke_counts={
            label: {
                lane: sum(pair[label]["lanes"][lane]["negative_raw_levels"] > 0 for pair in analyses) for lane in lanes
            }
            for label in ("deficit", "control")
        },
        scope="Read-only source terms at the original 4° phase-zero inputs projected to nonnegative TKE. Each intervention changes only the stated terms in the frozen TKE right-hand side. The positive controls are stock comparisons rather than tests of removing prescribed diffusivity when prognostic mixing is active.",
        ordinary_steps=0,
        AD_calls=0,
        host_seconds=time.monotonic() - started,
        specification=specification,
        producer=ref(__file__),
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
