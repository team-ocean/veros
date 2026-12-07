"""Verify held-out TKE crossing and day-20 pressure predictions."""

import json
from pathlib import Path
import time

import numpy as np

from published_anchor_pressure_crossing_v1 import PREFIX, input_evidence
from published_directional_ordinary_v1 import read
from published_geometry_anchor_v1 import ROOT, sha256


def main(output):
    started = time.monotonic()
    names = (f"{PREFIX}-specification.json", f"{PREFIX}/native.json", f"{PREFIX}-guard.json")
    spec, raw, guard = [read(name) for name in names]
    window, win_spec, single = input_evidence(spec)
    event = read(win_spec["tke_event"], win_spec["tke_event_sha256"])
    assert raw["status"] == "completed_pressure_crossing_holdouts" and raw["anchor_fields"] == 137
    assert raw["new_ocean_steps"] == spec["budget"]["native_steps"] == 40
    assert raw["producer_sha256"] == spec["producer_sha256"] == sha256(ROOT / "published_anchor_pressure_crossing_v1.py")
    assert raw["specification_sha256"] == sha256(ROOT / names[0])
    assert not guard.get("returncode") and not guard.get("stop_reason")
    budget = guard["resource_budget"]
    assert budget["seconds"] <= spec["budget"]["timeout_seconds"]
    assert budget["sampled_peak_process_tree_mib"] <= spec["budget"]["process_memory_mib"]
    base_day, stage_day = single["anchor_day"], spec["stage_day"]
    focal = window["focal_by_day"]
    i = stage_day - base_day - 1
    margin = focal["baseline"][i][0]
    training = window["rows"]["du"]["centered"][0]
    jump = (window["rows"]["du"]["adjoint"] - training["signed_one_sided"][1]) * training["epsilon"]
    assert jump == spec["pressure_jump_prediction"]
    slope = {}
    for label, item in window["rows"].items():
        radius = item["centered"][1]["epsilon"]
        slope[label] = (focal[f"{label}_1_plus"][i][0] - margin) / radius
        root = margin / slope[label]
        assert root == spec["estimated_radius"][label]
        assert spec["holdouts"][label] == dict(recipient_on=-0.9*root, recipient_off=-1.1*root)
    payload = ROOT / PREFIX / "holdout-pressures.npz"
    snapshot_name = "published-anchor-pressure-window-v1/ordinary.npz"
    assert sha256(payload) == raw["payload_sha256"]
    assert sha256(ROOT / snapshot_name) == window["sources"][snapshot_name]
    results = {}
    with np.load(payload, allow_pickle=False) as holdouts, np.load(ROOT / snapshot_name, allow_pickle=False) as saved:
        base = saved["baseline_pressure"].astype(np.longdouble)
        interior = saved["wet_w"][..., -1]
        shape = (saved["du_0_minus_pressure"].astype(np.longdouble) - base) + training["epsilon"] * (
            saved["du_1_plus_pressure"].astype(np.longdouble) - base) / single["scales"][1]
        field_scale = np.linalg.norm(shape[interior])
        assert field_scale > 0
        for key, lane in raw["lanes"].items():
            label, side = key.split("_", 1)
            assert lane["alpha"] == spec["holdouts"][label][side]
            assert [row["day"] for row in lane["daily"]] == list(range(base_day+1, win_spec["end_day"]+1))
            alpha = lane["alpha"]
            delta = holdouts[key].astype(np.longdouble) - base
            measured = float(sum(np.longdouble(weight) * delta[x - 2, y - 2] for x, y, weight in single["pressure_weights"]))
            linear = alpha * window["rows"][label]["adjoint"]
            remainder = measured - linear
            expected_on = side == "recipient_on"
            predicted_jump = 0 if expected_on else jump
            predicted_margin = margin + alpha * slope[label]
            actual_margin, actual_kappaH = lane["daily"][i]["focal_tke"], lane["daily"][i+1]["focal_kappaH"]
            floor = event["daily_closure"][win_spec["published_path"]][str(stage_day + 1)]["background_floor"]
            sign_ok = bool((actual_margin > 0) == expected_on)
            activation_ok = bool((actual_kappaH > floor) == expected_on)
            fraction_error = abs(remainder - predicted_jump) / abs(jump)
            model_field = alpha * (saved[f"{label}_1_plus_pressure"].astype(np.longdouble)-base) / single["scales"][1]
            spatial_error = np.linalg.norm((delta - model_field - (0 if expected_on else shape))[interior]) / field_scale
            results[key] = dict(
                alpha=alpha, predicted_input_tke=predicted_margin, actual_input_tke=actual_margin, day18_kappaH=actual_kappaH,
                predicted_pressure_jump=predicted_jump, measured_pressure_jump=remainder, error_fraction_of_predicted_jump=fraction_error,
                spatial_l2_error_fraction_of_archived_jump=float(spatial_error),
                changed_recipients=sum(d["changed_recipients"] for d in lane["daily"]),
                changed_diffusivity=sum(d["changed_diffusivity"] for d in lane["daily"]),
                passes=bool(sign_ok and activation_ok and fraction_error <= spec["jump_relative_tolerance"]))
    result = dict(status="independently_verified_pressure_crossing_holdouts", all_holdouts_pass=all(row["passes"] for row in results.values()),
                  results=results, estimated_negative_threshold_magnitudes=spec["estimated_radius"], prediction_jump=jump,
                  forward_steps=raw["new_ocean_steps"], reverse_calls=0, guarded_seconds=budget["seconds"],
                  combined_window_and_holdout_seconds=window["guarded_seconds"] + budget["seconds"],
                  linked_cache_and_pressure_seconds=window["linked_cache_and_pressure_seconds"] + budget["seconds"],
                  sources={name: sha256(ROOT / name) for name in (*names, spec["window"], f"{PREFIX}/holdout-pressures.npz")},
                  seconds=time.monotonic() - started, verifier_sha256=sha256(Path(__file__)),
                  scope="Held-out negative old-momentum perturbations, the archived day-10 to day-20 path and the sampled pressure observation. The predicted jump is trained on one previous crossing. No centered derivative scale or original geometry objective is admitted by this test.")
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
