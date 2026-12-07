"""Reconstruct the physical fluxes and compare same-grid finite aperture changes."""

import json
from pathlib import Path
import time

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref
from passage_whole_cell_cpu_v1_verify import DIRECTIONAL, measure, run_initial_verification

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-uniform-depth-changes-cpu-v1"


def check_metrics(lane):
    metric = json.loads(checked(lane["native_metric_evidence"]).read_text())
    assert metric["validated_before_step"]
    np.testing.assert_array_equal(metric["spacing_m"], np.full(160, 5))
    np.testing.assert_array_equal(metric["face_depths_m"], np.arange(-795, 1, 5))
    np.testing.assert_array_equal(metric["tracer_centres_m"], np.arange(-797.5, 0, 5))
    assert metric["minimum_center_to_face_m"] == 2.5


def compare(candidate, reference, fraction):
    assert np.isfinite(candidate).all() and np.isfinite(reference).all() and (reference != 0).all()
    error = abs(candidate - reference) / abs(reference)
    sign = np.sign(candidate) == np.sign(reference)
    return dict(whole_sv=dict(zip(DIRECTIONAL, candidate, strict=True)),
        partial_sv=dict(zip(DIRECTIONAL, reference, strict=True)),
        relative_errors=dict(zip(DIRECTIONAL, error, strict=True)),
        signs_match=bool(sign.all()), passes=bool(sign.all() and np.all(error <= fraction)))


def main():
    began = time.monotonic()
    report_ref = ref(ROOT / PREFIX / "result.json")
    guard_ref = ref(ROOT / (PREFIX + "-guard.json"))
    report = json.loads(checked(report_ref).read_text())
    guard = json.loads(checked(guard_ref).read_text())
    spec = json.loads(checked(report["specification"]).read_text())
    assert report["status"] in ("measured", "baseline_screen_failed")
    assert guard.get("status") not in ("resource_stop", "error")
    assert report["AD_calls"] == report["optimization_calls"] == 0
    verified = json.loads(checked(spec["verified_uniform_155"]).read_text())
    old = json.loads(checked(verified["report"]).read_text())
    old_155 = {**old["whole"], "native_metric_evidence": old["native_metric_evidence"]}
    partial = json.loads(checked(spec["finite_report"]).read_text())["depths"]
    baseline = json.loads(checked(spec["baseline_report"]).read_text())["along"]

    depths = (155, 175, 195) if report["status"] == "measured" else (155, 175)
    layers = np.asarray(spec["layer_thickness_m"])
    keep = [0, 1, 3]
    rows = {}
    ordinary_steps = 0
    for depth in depths:
        whole = old_155 if depth == 155 else report["depths"][str(depth)]
        saved = baseline if depth == 175 else partial[str(depth)]["along"]
        check_metrics(whole)
        run_initial_verification(whole, {**spec, "depth_m": depth})
        assert whole["steps"] == spec["steps_per_grid"]
        assert whole["maximum_CFL"] <= .5 and whole["maximum_inventory_relative_drift"] <= 1e-12
        if depth != 155:
            ordinary_steps += whole["steps"]
        logical_volume = 110000 * 120000 * 800 + 10000 * 40000 * depth
        assert whole["water_volume_m3"] == logical_volume
        np.testing.assert_allclose(whole["initial_inventory"][1], 35 * logical_volume, rtol=4e-15, atol=0)
        cuts, tolerance = spec["cuts_m"], spec["storage_relative_tolerance"]
        a, ha = measure(whole, layers, depth, cuts, tolerance)
        b, hb = measure(saved, np.full(32, 25), depth, cuts, tolerance)
        assert ha.sum() == hb.sum() == depth
        rows[str(depth)] = {str(cut): compare(np.asarray(a[str(cut)]["flow"])[keep], np.asarray(b[str(cut)]["flow"])[keep],
            spec["comparison_fraction"]) for cut in cuts}

    all_endpoints = all(check["passes"] for depth in rows.values() for check in depth.values())
    if report["status"] == "baseline_screen_failed":
        assert not all(check["passes"] for check in rows["175"].values())
    else:
        assert ordinary_steps == spec["budget"]["maximum_ordinary_steps"]
    changes = {}
    for depth in (value for value in map(str, depths) if value != "175"):
        changes[depth] = {}
        for cut in map(str, spec["cuts_m"]):
            trial, reference = rows[depth][cut], rows["175"][cut]
            whole, saved = (np.asarray(list(trial[name].values())) - np.asarray(list(reference[name].values()))
                for name in ("whole_sv", "partial_sv"))
            changes[depth][cut] = compare(whole, saved, spec["comparison_fraction"])
    all_changes = len(changes) == 2 and all(check["passes"] for depth in changes.values() for check in depth.values())
    results = dict(status="verified_independent_finite_whole_cell_comparison",
        section_passes=all_endpoints, finite_change_passes=all_changes, endpoints=rows, finite_changes=changes,
        ordinary_steps=ordinary_steps, reused_native_steps=old_155["steps"], AD_calls=0, optimization_calls=0,
        original_coupled_gate_passes=False, report=report_ref, resource_guard=guard_ref, producer=ref(__file__),
        guarded_seconds=guard["resource_budget"]["seconds"], host_seconds=time.monotonic() - began)
    with (ROOT / (PREFIX + "-decision.json")).open("x") as stream:
        json.dump(results, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
