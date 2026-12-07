"""Audit the uniform realization and measure its difference from the partial-cell run."""

import json
from pathlib import Path
import time

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref
from passage_whole_cell_cpu_v1_verify import DIRECTIONAL, measure, run_initial_verification

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-uniform-whole-cell-cpu-v1"


def main():
    began = time.monotonic()
    report_ref = ref(ROOT / PREFIX / "result.json")
    guard_ref = ref(ROOT / (PREFIX + "-guard.json"))
    report = json.loads(checked(report_ref).read_text())
    guard = json.loads(checked(guard_ref).read_text())
    spec = json.loads(checked(report["specification"]).read_text())
    parent = json.loads(checked(spec["finite_report"]).read_text())
    baseline = json.loads(checked(spec["baseline_report"]).read_text())["along"]
    assert report["status"] == "measured" and guard.get("status") not in ("resource_stop", "error")
    assert report["AD_calls"] == report["optimization_calls"] == 0
    metrics = json.loads(checked(report["native_metric_evidence"]).read_text())
    assert metrics["validated_before_step"]
    np.testing.assert_array_equal(metrics["tracer_centres_m"], np.arange(-797.5, 0, 5))
    np.testing.assert_array_equal(metrics["face_depths_m"], np.arange(-795, 1, 5))
    np.testing.assert_array_equal(metrics["spacing_m"], np.full(160, 5))
    assert metrics["minimum_center_to_face_m"] == 2.5
    depth, fraction, cuts = spec["depth_m"], spec["comparison_fraction"], spec["cuts_m"]
    whole = report["whole"]
    partial = parent["depths"][str(depth)]["along"]
    assert whole["steps"] == spec["budget"]["maximum_ordinary_steps"]
    assert whole["maximum_CFL"] <= .5 and whole["maximum_inventory_relative_drift"] <= 1e-12
    assert whole["water_volume_m3"] == partial["water_volume_m3"] == 110000 * 120000 * 800 + 10000 * 40000 * depth
    np.testing.assert_allclose(whole["initial_inventory"], partial["initial_inventory"], rtol=4e-15, atol=0)
    run_initial_verification(whole, spec)

    layers = np.asarray(spec["layer_thickness_m"])
    a, ha = measure(whole, layers, depth, cuts, spec["storage_relative_tolerance"])
    b, hb = measure(partial, np.full(32, 25), depth, cuts, spec["storage_relative_tolerance"])
    zero, _ = measure(baseline, np.full(32, 25), 175, cuts, spec["storage_relative_tolerance"])
    edges_whole = -depth + np.r_[0, np.cumsum(ha)]
    edges_partial = -depth + np.r_[0, np.cumsum(hb)]
    overlap = np.maximum(0, np.minimum(edges_whole[1:, None], edges_partial[None, 1:]) -
        np.maximum(edges_whole[:-1, None], edges_partial[None, :-1]))
    np.testing.assert_array_equal(overlap.sum(axis=0), hb)
    np.testing.assert_array_equal(overlap.sum(axis=1), ha)
    rows = {}
    keep = [0, 1, 3]
    for cut in map(str, cuts):
        realized = np.asarray(a[cut]["flow"])[keep]
        target = np.asarray(b[cut]["flow"])[keep]
        start = np.asarray(zero[cut]["flow"])[keep]
        assert (target > 0).all() and (target - start != 0).all()
        relative = abs(realized - target) / target
        relative_change = abs(realized - target) / abs(target - start)
        fine = a[cut]["occupied_layer_velocity"]
        averaged = fine @ overlap / hb
        raw_signed = np.sum(fine * ha, dtype=np.longdouble) * 5000 / 1e6
        projected_signed = np.sum(averaged * hb, dtype=np.longdouble) * 5000 / 1e6
        np.testing.assert_allclose(raw_signed, projected_signed, atol=1e-14, rtol=0)
        within_coarse_rectification = float((np.sum(abs(fine) * ha, dtype=np.longdouble) -
            np.sum(abs(averaged) * hb, dtype=np.longdouble)) * 5000 / 2e6)
        rows[cut] = dict(whole_sv=dict(zip(DIRECTIONAL, realized, strict=True)),
            partial_sv=dict(zip(DIRECTIONAL, target, strict=True)),
            endpoint_relative_errors=dict(zip(DIRECTIONAL, relative, strict=True)),
            fixed_baseline_change_relative_errors=dict(zip(DIRECTIONAL, relative_change, strict=True)),
            finished_directional_flux_lost_aggregating_to_partial_layers_sv=within_coarse_rectification,
            net_difference_sv=a[cut]["flow"][2] - b[cut]["flow"][2])
    derived = dict(status="verified_admissible_whole_cell_aperture_comparison", metric_admissible=True,
        section_passes=all(error <= fraction for row in rows.values() for error in row["endpoint_relative_errors"].values()),
        fixed_baseline_change_within_scale=all(error <= fraction for row in rows.values()
            for error in row["fixed_baseline_change_relative_errors"].values()),
        sections=rows, original_coupled_gate_passes=False, report=report_ref, resource_guard=guard_ref, producer=ref(__file__),
        ordinary_steps=whole["steps"], AD_calls=0, optimization_calls=0,
        guarded_seconds=guard["resource_budget"]["seconds"], host_seconds=time.monotonic() - began)
    with (ROOT / (PREFIX + "-decision.json")).open("x") as stream:
        json.dump(derived, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
