"""Verify the matched native surface allocation against the frozen prediction."""

import json
import time
from pathlib import Path

import numpy as np
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-surface-work-match-check-v1"


def load(item):
    return json.loads(checked(item).read_text())


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    measured = load(spec["matched"])
    options = load(measured["specification"])
    original = load(options["baseline_annual"])
    forecast = load(options["failure_witness"])
    step = options["activation_step"]
    assert measured["status"] == "completed_seasonal_transfer" and measured["ordinary_steps"] == step
    assert original["ordinary_steps"] == forecast["step"] == step
    fields = ("raw_minimum_m2_s2", "final_minimum_m2_s2", "eke_minimum_m2_s2")
    tolerance = spec["cross_program_energy_tolerance_m2_s2"]
    prefix_error = 0.0
    for old, new in zip(original["steps"][: step - 1], measured["steps"][: step - 1], strict=True):
        assert old["step"] == new["step"] and old.get("failure_gate") == new.get("failure_gate")
        assert not new["work_budget"]["surface_debit_bound_active"]
        prefix_error = max(prefix_error, *(abs(new[key] - old[key]) for key in fields))
    assert prefix_error <= tolerance
    row = measured["steps"][-1]
    actual = row["work_budget"]
    predicted = forecast["outcomes"]["incoming_stock"]
    assert actual["surface_debit_bound_active"]
    assert row["raw_negative_levels"] == row["final_negative_levels"] == row["eke_negative_levels"] == 0
    assert row["maximum_surface_tke_correction_m3_s3"] == 0 and row["transport_inventory"]["passes"]
    np.testing.assert_allclose(
        actual["global_signed_power_w"], forecast["total_requested_power_w"], rtol=spec["cross_program_power_tolerance"]
    )
    np.testing.assert_allclose(
        actual["surface_fraction"], predicted["surface_fraction"], rtol=spec["cross_program_power_tolerance"]
    )
    np.testing.assert_allclose(
        row["raw_minimum_m2_s2"],
        predicted["minimum_raw_tke_m2_s2"],
        atol=spec["prediction_energy_tolerance_m2_s2"],
        rtol=0,
    )
    settings = load(options["preparation"])["model_settings"]
    dt = settings["dt_mom"]
    witnesses = []
    with (
        np.load(checked(row["arrays"]), allow_pickle=False) as latest,
        np.load(checked(original["steps"][-1]["arrays"]), allow_pickle=False) as prior,
    ):
        wet = prior["water"]
        np.testing.assert_array_equal(wet, latest["water"])
        incoming_error = float(np.max(np.abs(latest["input_tke"][wet] - prior["input_tke"][wet])))
        assert incoming_error < tolerance
        for label in ("a", "b", "b_edge", "c"):
            np.testing.assert_allclose(latest[label][wet], prior[label][wet], rtol=1e-7, atol=1e-9, err_msg=label)
        delta = prior["P_diss_adv"] - latest["P_diss_adv"]
        rhs_expected = prior["rhs"] + dt * delta * latest["nominal_width"] / latest["occupied_width"]
        residual_maximum = float(np.max(np.abs((rhs_expected - latest["rhs"])[wet])))
        assert residual_maximum < tolerance
        for witness in forecast["witnesses"]:
            idx = tuple(witness["owned_index"])
            before, after = float(prior["sol"][idx]), float(latest["sol"][idx])
            theoretical = witness["incoming_stock_capped_raw_tke_m2_s2"]
            assert before < 0 < after and abs(theoretical - after) < spec["prediction_energy_tolerance_m2_s2"]
            witnesses.append(
                dict(
                    owned_index=list(idx),
                    prior_raw_tke_m2_s2=before,
                    predicted_raw_tke_m2_s2=theoretical,
                    native_raw_tke_m2_s2=after,
                )
            )
    report = dict(
        status="verified_native_surface_debit_match",
        step=step,
        witnesses=witnesses,
        maximum_prefix_minimum_energy_difference_m2_s2=prefix_error,
        maximum_incoming_tke_difference_m2_s2=incoming_error,
        maximum_matched_rhs_defect_m2_s2=residual_maximum,
        signed_power_w=actual["global_signed_power_w"],
        signed_power_defect_w=actual["global_power_defect_w"],
        surface_fraction=actual["surface_fraction"],
        exact_surface_correction=row["maximum_surface_tke_correction_m3_s3"],
        host_seconds=time.monotonic() - started,
        ordinary_steps=0,
        AD_calls=0,
        specification=specification,
        producer=ref(__file__),
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
