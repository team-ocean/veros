"""Verify the matched change to EKE-linked isoneutral transport."""

import json
import time
from pathlib import Path

import numpy as np
from global_adjustment_seasonal_eke_balance_v2 import balance
from global_adjustment_seasonal_iso_balance_v1 import recover
from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-seasonal-iso-linked-check-v1"


def load(item):
    return json.loads(checked(item).read_text())


def main():
    started = time.monotonic()
    specification = ref(ROOT / (PREFIX + "-specification.json"))
    spec = load(specification)
    checked(spec["producer"])
    measured = load(spec["experiment"])
    options = load(measured["specification"])
    parent = load(options["preparation"])
    counterpart = load(options["counterpart"])
    old_eke_balance = load(options["eke_balance"])
    old_eke_observer = load(load(old_eke_balance["specification"])["observed"])
    old_finite = load(spec["original_finite_balance"])
    criteria = load(old_finite["specification"])
    assert counterpart["ordinary_steps"] == options["observed_step"]
    assert measured["ordinary_steps"] >= options["observed_step"]
    assert measured["status"] in {"completed_seasonal_transfer", "observed_seasonal_transfer_failure"}
    target = tuple(options["witness_owned_index"])
    step = options["observed_step"]
    keys = ("raw_minimum_m2_s2", "final_minimum_m2_s2", "eke_minimum_m2_s2")
    prefix_error = 0.0
    for old, new in zip(counterpart["steps"][: step - 1], measured["steps"][: step - 1], strict=True):
        assert old["step"] == new["step"] and old.get("failure_gate") == new.get("failure_gate")
        error = max(abs(new[key] - old[key]) for key in keys)
        prefix_error = max(prefix_error, error)
    assert prefix_error <= spec["cross_program_energy_tolerance_m2_s2"]
    observations = measured["matched_source_stages"]
    with (
        np.load(checked(old_eke_observer["eke_source_stages"]), allow_pickle=False) as old_eke,
        np.load(checked(observations["eke_split"]), allow_pickle=False) as new_eke,
        np.load(checked(counterpart["isoneutral_stages"]["iso_temp"]), allow_pickle=False) as old_t,
        np.load(checked(counterpart["isoneutral_stages"]["iso_salt"]), allow_pickle=False) as old_s,
        np.load(checked(observations["iso_temp"]), allow_pickle=False) as new_t,
        np.load(checked(observations["iso_salt"]), allow_pickle=False) as new_s,
        np.load(checked(measured["steps"][step - 1]["arrays"]), allow_pickle=False) as matched,
    ):
        wet = matched["water"]
        input_error = float(np.max(np.abs(new_eke["incoming"][wet] - old_eke["incoming"][wet])))
        assert input_error <= spec["cross_program_energy_tolerance_m2_s2"]
        tracer_error = {}
        for name, old, new in (("temperature", old_t, new_t), ("salinity", old_s, new_s)):
            error = float(np.max(np.abs(new["pre"][wet] - old["pre"][wet])))
            assert error <= spec["cross_program_tracer_tolerance"]
            tracer_error[name] = error
        settings = parent["model_settings"]
        ek = balance(new_eke, matched, settings, options["sign_margin_m2_s2"])
        finite = recover(new_t, new_s, matched, parent, options, criteria, target, wet)
        rate = float(new_t["local_K"][1, 1, target[2]])
        predicted_rate = load(options["funding_evidence"])["eke_linked_diffusivity_at_witness_m2_s"]
        np.testing.assert_allclose(rate, predicted_rate, rtol=2e-7)
        witness = dict(
            owned_index=list(target),
            diffusivity_m2_s=rate,
            incoming_eke_m2_s2=float(new_eke["incoming"][target]),
            raw_eke_m2_s2=float(new_eke["raw"][target]),
            final_eke_m2_s2=float(new_eke["final"][target]),
            native_charge_m2_s2=finite["witness"]["native_charge_m2_s2"],
            finite_charge_m2_s2=finite["witness"]["finite_charge_m2_s2"],
        )
    result = dict(
        status="verified_matched_eke_linked_diffusivity",
        rollout_status=measured["status"],
        step=step,
        subsequent_steps=measured["ordinary_steps"] - step,
        witness=witness,
        stage_negative_levels=ek["stage_negative_levels"],
        maximum_prefix_minimum_energy_difference_m2_s2=prefix_error,
        maximum_incoming_eke_difference_m2_s2=input_error,
        maximum_pre_isoneutral_tracer_differences=tracer_error,
        global_finite_isoneutral_enthalpy_change_j=finite["total_finite_enthalpy_change_j"],
        original_global_finite_isoneutral_enthalpy_change_j=old_finite["total_finite_enthalpy_change_j"],
        global_finite_enthalpy_closure_defect_j=finite["remaining_global_enthalpy_defect_j"],
        host_seconds=time.monotonic() - started,
        ordinary_steps=0,
        AD_calls=0,
        specification=specification,
        producer=ref(__file__),
    )
    with (ROOT / (PREFIX + "-decision.json")).open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
