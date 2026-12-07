"""Reconstruct section budgets and baseline-subtracted finite aperture responses."""

import json
import math
from pathlib import Path
import time

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-anisotropic-finite-cpu-v1"
DIRECTIONS = ("eastward", "westward", "paired")


def measure(lane, cuts, depth, dy, storage_tolerance):
    with np.load(checked(lane["endpoint"])) as data:
        assert data["dx"] == 2500 and data["dy"] == dy and data["dz"] == 25
        x_edges = np.arange(2500, 120001, 2500)
        y = (np.arange(120000 // dy) + .5) * dy
        np.testing.assert_array_equal(data["xu"], x_edges)
        np.testing.assert_array_equal(data["yt"], y)
        assert np.isfinite(data["u"]).all()
        in_gap = (y >= 40000) & (y <= 80000)
        full, residue = divmod(depth, 25)
        occupied_height = np.zeros(32)
        occupied_height[-full:] = 25
        if residue:
            occupied_height[-full - 1] = residue
        layer_area = (dy * occupied_height[None, :] * in_gap[:, None])
        assert layer_area.sum() == 40000 * depth
        measured = {}
        for cut in cuts:
            face = cut // 2500 - 1
            np.testing.assert_allclose(data["hfacU"][face], layer_area / (25 * dy), rtol=0, atol=2e-15)
            velocity = data["u"][face]
            east = math.fsum((np.maximum(velocity, 0) * layer_area).ravel()) / 1e6
            west = math.fsum((np.maximum(-velocity, 0) * layer_area).ravel()) / 1e6
            net = math.fsum((velocity * layer_area).ravel()) / 1e6
            wet = np.ones_like(data["surface_wet"][:face + 1])
            ridge = (x_edges[:face + 1] > 60000) & (x_edges[:face + 1] <= 70000)
            wet[ridge] = in_gap
            np.testing.assert_array_equal(data["surface_wet"][:face + 1], wet)
            storage = math.fsum(data["surface_pressure_change"][:face + 1][wet]) * 2500 * dy / (75 * 9.81 * 1e6)
            values = [east, west, net, min(east, west), storage]
            np.testing.assert_allclose(values, list(lane["sections"][str(cut)].values()), rtol=0, atol=1e-12)
            assert abs(storage + net) <= storage_tolerance * max(east, west, abs(storage), 1e-6)
            measured[str(cut)] = np.asarray([east, west, min(east, west)])
    return measured


def compare(target, actual, fraction):
    assert np.isfinite(target).all() and np.isfinite(actual).all() and (target != 0).all()
    errors = abs(actual - target) / abs(target)
    return dict(reference_sv=dict(zip(DIRECTIONS, target, strict=True)),
        candidate_sv=dict(zip(DIRECTIONS, actual, strict=True)),
        relative_errors=dict(zip(DIRECTIONS, errors, strict=True)),
        signs_match=bool(np.all(np.sign(target) == np.sign(actual))),
        passes=bool(np.all(errors <= fraction) and np.all(np.sign(target) == np.sign(actual))))


def main():
    began = time.monotonic()
    report_ref = ref(ROOT / PREFIX / "result.json")
    guard_ref = ref(ROOT / (PREFIX + "-guard.json"))
    report = json.loads(checked(report_ref).read_text())
    guard = json.loads(checked(guard_ref).read_text())
    spec = json.loads(checked(report["specification"]).read_text())
    prior = json.loads(checked(spec["baseline_decision"]).read_text())
    baseline = json.loads(checked(spec["baseline_report"]).read_text())
    assert prior["anisotropic_three_section_passes"] and prior["report"] == spec["baseline_report"]
    assert report["status"] == "measured" and guard.get("status") not in ("resource_stop", "error")
    assert report["baseline_sections_and_independent_oracle_verified"]
    assert report["AD_calls"] == report["optimization_calls"] == 0
    cuts = spec["cuts_m"]
    stage = {name: measure(baseline[name], cuts, spec["baseline_depth_m"], dy, spec["storage_relative_tolerance"])
        for name, dy in (("square", 2500), ("along", 5000))}
    results = {}
    ordinary_steps = 0
    for depth in spec["depths_m"]:
        depth_rows = report["depths"][str(depth)]
        endpoints = {}
        for name, dy in (("square", 2500), ("along", 5000)):
            lane = depth_rows[name]
            assert lane["steps"] == spec["steps_per_grid"]
            assert lane["maximum_CFL"] <= .5 and lane["maximum_inventory_relative_drift"] <= 1e-12
            assert lane["endpoint_max_density_change_kg_m3"] > 0
            assert lane["endpoint_max_hydrostatic_pressure_change_m2_s2"] > 0
            expected_volume = 110000 * 120000 * 800 + 10000 * 40000 * depth
            assert lane["water_volume_m3"] == expected_volume
            np.testing.assert_allclose(lane["initial_inventory"][1], 35 * expected_volume, rtol=4e-15, atol=0)
            endpoints[name] = measure(lane, cuts, depth, dy, spec["storage_relative_tolerance"])
            ordinary_steps += lane["steps"]
        np.testing.assert_allclose(depth_rows["square"]["initial_inventory"], depth_rows["along"]["initial_inventory"],
            rtol=4e-15, atol=0)
        fraction = spec["comparison_fraction"]
        results[str(depth)] = {str(cut): dict(
            endpoints=compare(endpoints["square"][str(cut)], endpoints["along"][str(cut)], fraction),
            signed_changes=compare(endpoints["square"][str(cut)] - stage["square"][str(cut)],
                endpoints["along"][str(cut)] - stage["along"][str(cut)], fraction))
            for cut in cuts}

    assert ordinary_steps == spec["budget"]["maximum_ordinary_steps"]
    endpoint_pass = all(section["endpoints"]["passes"] for depth in results.values() for section in depth.values())
    finite_pass = all(section["signed_changes"]["passes"] for depth in results.values() for section in depth.values())
    decision = dict(status="verified_scoped_native_finite_aperture_response", endpoint_passes=endpoint_pass,
        finite_change_passes=finite_pass, results=results, original_coupled_gate_passes=False,
        ordinary_steps=ordinary_steps, AD_calls=0, optimization_calls=0, producer=ref(__file__),
        report=report_ref, resource_guard=guard_ref, guarded_seconds=guard["resource_budget"]["seconds"],
        host_seconds=time.monotonic() - began)
    with (ROOT / (PREFIX + "-decision.json")).open("x") as stream:
        json.dump(decision, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
