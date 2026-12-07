"""Verify when and where the three native convective diffusivity histories differ."""

import json
from pathlib import Path
import time

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-195-convection-audit-v1"


def measure(lane, steps):
    assert lane["steps"] == steps
    assert lane["west_history_bitwise"] and all(lane["replay_fields_bitwise"].values())
    with np.load(checked(lane["predicate_history"])) as data:
        wet = data["wet_support"]
        assert wet.shape == (48, 24, 31) and wet.any()
        assert len(data["activity"]) == steps
        counts = np.unpackbits(data["activity"], axis=1, count=wet.size).reshape(steps, *wet.shape).astype(bool)
        assert not counts[:, ~wet].any()
        assert np.isfinite(data["minimum_abs_Nsqr"]).all()
    return counts, wet


def compare(baseline, trial, first):
    difference = baseline != trial
    per_step = difference.sum(axis=(1, 2, 3))
    changed = np.flatnonzero(per_step > 0)
    if changed.size:
        observed_first = np.argwhere(difference[changed[0]])
        expected_first = [item["index"] for item in first]
        np.testing.assert_array_equal(observed_first, expected_first)
        assert all(item["step"] == changed[0] + 1 and
            (item["current_Nsqr_s_minus_2"] < 0) == item["trial_convective"] and
            item["trial_convective"] != item["baseline_convective"] for item in first)
    else:
        assert not first
    different_coordinates = np.argwhere(difference.any(axis=0))
    return dict(changed_steps=int(changed.size), changed_cell_steps=int(per_step.sum()),
        unique_changed_interfaces=int(different_coordinates.shape[0]),
        first_step=int(changed[0] + 1) if changed.size else None,
        last_step=int(changed[-1] + 1) if changed.size else None,
        new_convective_cell_steps=int(np.count_nonzero(trial & ~baseline)),
        former_convective_cell_steps=int(np.count_nonzero(baseline & ~trial)),
        changed_interface_x_range_m=(float(1250 + 2500 * different_coordinates[:, 0].min()),
            float(1250 + 2500 * different_coordinates[:, 0].max())) if different_coordinates.size else None,
        first_changed_cells=first)


def main():
    began = time.monotonic()
    report_ref = ref(ROOT / PREFIX / "result.json")
    guard_ref = ref(ROOT / (PREFIX + "-guard.json"))
    report = json.loads(checked(report_ref).read_text())
    guard = json.loads(checked(guard_ref).read_text())
    spec = json.loads(checked(report["specification"]).read_text())
    tangent = json.loads(checked(spec["tangent_decision"]).read_text())
    assert not tangent["local_tangent_passes"] and tangent["paired_selectors_unchanged"]
    assert report["status"] == "measured" and guard.get("status") not in ("resource_stop", "error")
    assert report["AD_calls"] == report["optimization_calls"] == 0
    steps = spec["steps_per_grid"]
    natural = report["depths"]
    baseline, wet = measure(natural["195"], steps)
    counts = {}
    base_count = int(baseline.sum())
    for depth in ("194.9", "195.1"):
        activity, support = measure(natural[depth], steps)
        np.testing.assert_array_equal(wet, support)
        counts[depth] = compare(baseline, activity, natural[depth]["first_changed_wet_inputs"])
    result = dict(status="verified_native_convective_diffusivity_activity", baseline_convective_cell_steps=base_count,
        comparisons=counts, coefficient_ratio=1.0 / spec["background_kappaH_m2_per_s"],
        all_endpoints_and_west_histories_bitwise=True,
        identical_convective_schedules=all(row["changed_steps"] == 0 for row in counts.values()),
        ordinary_steps=len(natural) * steps, AD_calls=0, optimization_calls=0,
        original_coupled_gate_passes=False, report=report_ref, resource_guard=guard_ref, producer=ref(__file__),
        guarded_seconds=guard["resource_budget"]["seconds"], host_seconds=time.monotonic() - began)
    assert result["ordinary_steps"] == spec["budget"]["maximum_ordinary_steps"]
    with (ROOT / (PREFIX + "-decision.json")).open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
