"""Screen the saved global columns against existing energy-limited scopes."""

import json
from pathlib import Path
import time

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-funding-screen-v1"


def document(item):
    return json.loads(checked(item).read_text())


def column(data, i, settings, area, rho0, nsqr, shadow):
    wet = data["water"][i].astype(bool)
    levels = np.flatnonzero(wet)
    labels = data["edge"][i]
    widths = data["width"][i, wet]
    assert np.array_equal(np.flatnonzero(labels), levels[:1])
    diagonal = np.where(labels, data["b_edge"][i], data["b"][i])[wet]
    matrix = np.diag(diagonal) + np.diag(data["a"][i, levels[1:]], -1) + np.diag(data["c"][i, levels[:-1]], 1)
    native = data["rhs"][i, wet]
    incoming = data["input_tke"][i, wet]
    dt = settings["dt_mom"]
    assert np.all(incoming >= 0)
    # P_diss_v is stored on the nominal metric. Use the actual occupied
    # widths in the implicit equation and integrate that same measure.
    debit = dt * data["P_diss_v"][i, wet] * data["nominal_width"][i, wet] / widths
    other = native - incoming + debit
    surface_mechanical = dt * data["surface_forcing"][i] / widths[-1]
    direct_source = dt * data["forcing"][i, wet]
    direct_source[-1] += surface_mechanical
    np.testing.assert_allclose(direct_source, native - incoming, rtol=2e-13, atol=1e-16)
    value = np.linalg.solve(matrix, native)
    np.testing.assert_allclose(value, data["solution"][i, wet], rtol=2e-13, atol=1e-16)
    np.testing.assert_allclose(value, shadow["result_if_only_incoming_TKE_is_clipped_m2_per_s2"], rtol=2e-13, atol=1e-16)
    assert np.all(debit > 0) and np.all(other > 0)
    available = np.linalg.solve(matrix, incoming + other)
    response = np.linalg.solve(matrix, debit)
    limit = min(1., float(np.min(available / response)))
    admissible = np.linalg.solve(matrix, incoming + other - limit * debit)
    assert np.min(admissible) >= -1e-15
    if limit < 1:
        assert np.min(available - (limit + 1e-6) * response) < 0

    surface_floor_only = native.copy()
    surface_floor_only[-1] = max(native[-1], 0)
    unit = rho0 * area
    unbalanced = float(np.sum(widths * native) * unit)
    total_debit = float(np.sum(widths * debit) * unit)
    return dict(levels=levels.tolist(), wet_W_widths_m=widths.tolist(), input_Nsqr_s_minus_2=nsqr[wet].tolist(),
        incoming_tke_m2_per_s2=incoming.tolist(), net_rhs_m2_per_s2=native.tolist(),
        volume_conversion_debit_m2_per_s2=debit.tolist(), other_sources_including_surface_m2_per_s2=other.tolist(),
        mechanical_surface_source_m2_per_s2=float(surface_mechanical),
        net_rhs_equivalent_J=unbalanced, conversion_debit_equivalent_J=total_debit,
        minimum_funding_deficit_equivalent_J=max(0., -unbalanced),
        maximum_retained_conversion_fraction_same_matrix=limit,
        minimum_tke_if_only_surface_rhs_is_floored_m2_per_s2=float(np.linalg.solve(matrix, surface_floor_only).min()),
        minimum_tke_if_entire_conversion_debit_is_reassigned_m2_per_s2=float(available.min()))


def main():
    began = time.monotonic()
    spec_ref = ref(ROOT / (PREFIX + "-specification.json"))
    spec = document(spec_ref)
    checked(spec["producer"])
    replay = document(spec["projected_replay"])
    cause = document(spec["implicit_partition"])
    assert not replay["projected_map_physical_gate_passed"] and cause["packed_map_replay_bitwise"]
    observed = document(replay["report"])
    baseline = document(cause["report"])
    assert set(observed["changed_packed_map_fields"]) == {"tke", "dtke"}
    assert observed["columns"] == baseline["columns"]
    phase = document(spec["phase_native"])
    rho0 = phase["settings"]["rho_0"]
    settings = observed["settings"]
    assert settings["enable_partial_cells"] and not settings["enable_tke_positive_diffusion"]
    assert settings["enable_eke"] and not settings["enable_idemix"]
    with np.load(checked(observed["payload"]), allow_pickle=False) as data, np.load(checked(spec["phase_arrays"]), allow_pickle=False) as data_phase:
        rows = {}
        for i, label in enumerate(("focal", "comparison")):
            x, y = observed["columns"][i]
            rows[label] = column(data, i, settings, float(data_phase["area_t"][x+2, y+2]), rho0,
                data_phase["Nsqr"][x+2, y+2, :, 0], cause["columns"][label]["column"])
    focal, control = rows["focal"], rows["comparison"]
    assert np.all(np.asarray(focal["incoming_tke_m2_per_s2"]) == 0)
    assert np.all(np.asarray(focal["net_rhs_m2_per_s2"]) < 0) and focal["net_rhs_equivalent_J"] < 0
    assert np.all(np.asarray(focal["input_Nsqr_s_minus_2"]) > 0)
    assert focal["mechanical_surface_source_m2_per_s2"] > 0
    assert control["net_rhs_equivalent_J"] > 0 and control["maximum_retained_conversion_fraction_same_matrix"] == 1
    assert focal["minimum_tke_if_only_surface_rhs_is_floored_m2_per_s2"] < 0
    assert focal["minimum_tke_if_entire_conversion_debit_is_reassigned_m2_per_s2"] > 0

    examples = {key: document(spec[key]) for key in ("fresh_column", "local_bank", "transported_bank", "first_day_screen")}
    assert examples["fresh_column"]["status"] == "native_empty_startup_physical_step_and_package_verified"
    assert examples["local_bank"]["status"] == examples["transported_bank"]["status"] == "verified"
    assert examples["first_day_screen"]["new_ocean_calls"] == 0
    result = dict(status="verified_frozen_global_funding_admission_screen", columns=rows,
        focal_fixed_source_positivity_feasible=False,
        kernel_only_positive_diffusion_on_same_focal_rhs=dict(positive_part_activates=False,
            raw_interior_tke_m2_per_s2=focal["net_rhs_m2_per_s2"][:-1]),
        candidate_transfer=[
            dict(program="ENG-1 paired shear", matching="staggered friction work is explicit",
                gap="requires positive turbulence and complete wet columns"),
            dict(program="EOS5 fresh startup", matching="actual nonlinear EOS, same two clocks, exactly zero incoming TKE",
                gap="different captured source profile and 14 wet levels; no verification at this source deficit"),
            dict(program="V5 finite background bank", matching="exhausted turbulence and a separate background debit",
                gap="linear EOS in the validated fixture; no background-work reservoir or recharge declared in this global map"),
            dict(program="V4 transported turbulence bank", matching="stable stratification and imported energy for a previously empty interface",
                gap="validated linear EOS and within-column transport; no matching funded donor or nonlinear global application"),
        ],
        scope="Frozen native implicit source ledger. Energy-equivalent values use occupied W-cell volumes and reference density. They are not an independent finite potential-energy budget. Retaining a fraction of a diagnosed debit is an algebraic witness, not a closure or a transfer of work.",
        original_root_accepted=False, global_policy_admitted=False, ordinary_steps=0, AD_calls=0, optimization_calls=0,
        specification=spec_ref, producer=ref(__file__), host_seconds=time.monotonic()-began)
    with (ROOT / (PREFIX + "-decision.json")).open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
