"""Reconstruct the physical equivalence and compare independently realized fluxes."""

import json
import math
from pathlib import Path
import time

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-whole-cell-cpu-v1"
DIRECTIONAL = ("eastward", "westward", "paired")


def measure(lane, layers, depth, cuts, relative_tolerance):
    with np.load(checked(lane["endpoint"])) as data:
        if "dzt" in data:
            np.testing.assert_array_equal(data["dzt"], layers)
        edges = np.r_[-800, -800 + np.cumsum(layers)]
        y = (np.arange(24) + .5) * 5000
        x_edges = np.arange(2500, 120001, 2500)
        np.testing.assert_array_equal(data["xu"], x_edges)
        np.testing.assert_array_equal(data["yt"], y)
        np.testing.assert_array_equal(data["zw"], edges[1:])
        assert np.isfinite(data["u"]).all()
        in_gap = (y >= 40000) & (y <= 80000)
        # Clip each interval to the open water before projecting the occupied area.
        thickness = np.maximum(0, edges[1:] - np.maximum(edges[:-1], -depth))
        area = 5000 * thickness * in_gap[:, None]
        assert area.sum() == 40000 * depth
        measured = {}
        for cut in cuts:
            face = cut // 2500 - 1
            np.testing.assert_allclose(data["hfacU"][face], area / (5000 * layers), rtol=0, atol=2e-15)
            velocity = data["u"][face]
            signed = velocity * area / 1e6
            net = math.fsum(signed.ravel())
            magnitude = math.fsum(abs(signed).ravel())
            east, west = (magnitude + net) / 2, (magnitude - net) / 2
            wet = np.ones_like(data["surface_wet"][:face + 1])
            ridge = (x_edges[:face + 1] > 60000) & (x_edges[:face + 1] <= 70000)
            wet[ridge] = in_gap
            np.testing.assert_array_equal(data["surface_wet"][:face + 1], wet)
            storage = math.fsum(data["surface_pressure_change"][:face + 1][wet]) * 2500 * 5000 / (75 * 9.81 * 1e6)
            values = [east, west, net, min(east, west), storage]
            np.testing.assert_allclose(values, list(lane["sections"][str(cut)].values()), rtol=0, atol=1e-12)
            assert abs(storage + net) <= relative_tolerance * max(east, west, abs(storage), 1e-6)
            measured[str(cut)] = dict(flow=values, occupied_layer_velocity=velocity[np.ix_(in_gap, thickness > 0)])
    return measured, thickness[thickness > 0]


def run_initial_verification(whole, spec):
    with np.load(checked(whole["native_initial"])) as data:
        z = np.cumsum(data["dzt"]) - 800
        bottom = z - data["dzt"]
        x = data["xt"]
        y = data["yt"]
        in_ridge = (x > 60000) & (x < 70000)
        in_gap = (y > 40000) & (y < 80000)
        depth = np.where(in_ridge[:, None], spec["depth_m"] * in_gap, 800)
        np.testing.assert_array_equal(bottom >= -depth[..., None], data["hfacT"])
        np.testing.assert_array_equal(np.sum(data["hfacT"] * data["dzt"], axis=-1), depth)
        cell_volume = 2500 * 5000 * data["dzt"] * data["hfacT"]
        assert cell_volume.sum() == whole["water_volume_m3"]
        np.testing.assert_allclose([np.sum(data[name] * cell_volume) for name in ("temp", "salt")],
            whole["initial_inventory"], rtol=4e-15, atol=0)
        assert np.all(data["dv"] == 0)
        assert np.where(z == -spec["depth_m"])[0].size == 1


def main():
    began = time.monotonic()
    report_ref = ref(ROOT / PREFIX / "result.json")
    guard_ref = ref(ROOT / (PREFIX + "-guard.json"))
    report = json.loads(checked(report_ref).read_text())
    guard = json.loads(checked(guard_ref).read_text())
    spec = json.loads(checked(report["specification"]).read_text())
    parent = json.loads(checked(spec["finite_report"]).read_text())
    saved = json.loads(checked(spec["finite_decision"]).read_text())
    assert saved["finite_change_passes"] and saved["report"] == spec["finite_report"]
    assert report["status"] == "measured" and guard.get("status") not in ("resource_stop", "error")
    assert report["AD_calls"] == report["optimization_calls"] == 0
    whole = report["whole"]
    assert whole["steps"] == spec["budget"]["maximum_ordinary_steps"]
    assert whole["maximum_CFL"] <= .5 and whole["maximum_inventory_relative_drift"] <= 1e-12
    depth, fraction, cuts = spec["depth_m"], spec["comparison_fraction"], spec["cuts_m"]
    partial = parent["depths"][str(depth)]["along"]
    assert whole["water_volume_m3"] == partial["water_volume_m3"] == 110000 * 120000 * 800 + 10000 * 40000 * depth
    np.testing.assert_allclose(whole["initial_inventory"], partial["initial_inventory"], rtol=4e-15, atol=0)
    run_initial_verification(whole, spec)
    layers = np.asarray(spec["layer_thickness_m"])
    a, ha = measure(whole, layers, depth, cuts, spec["storage_relative_tolerance"])
    b, hb = measure(partial, np.full(32, 25), depth, cuts, spec["storage_relative_tolerance"])
    np.testing.assert_array_equal(ha, hb)
    errors, sections = {}, {}
    for cut in map(str, cuts):
        realized = np.asarray(a[cut]["flow"])[[0, 1, 3]]
        target = np.asarray(b[cut]["flow"])[[0, 1, 3]]
        assert (target > 0).all()
        errors[cut] = dict(zip(DIRECTIONAL, abs(realized - target) / target, strict=True))
        difference = (a[cut]["occupied_layer_velocity"] - b[cut]["occupied_layer_velocity"]) * (5000 * ha) / 1e6
        sections[cut] = dict(whole_sv=dict(zip(DIRECTIONAL, realized, strict=True)),
            partial_sv=dict(zip(DIRECTIONAL, target, strict=True)),
            net_difference_bottom_layer_sv=float(difference[:, 0].sum()), net_difference_total_sv=float(difference.sum()))
    rows = [np.asarray(lane["west_flow_sv"])[-96:, [0, 1, 3]] for lane in (whole, partial)]
    assert np.all(rows[1] > 0)
    last_two_hours = np.abs(rows[0] / rows[1] - 1)
    result = dict(status="verified_independent_whole_cell_aperture_comparison",
        section_passes=all(value <= fraction for row in errors.values() for value in row.values()),
        endpoint_relative_errors=errors, endpoint_sections=sections,
        west_last_two_hour_max_relative_error=float(last_two_hours.max()),
        west_last_two_hour_count_within_10pct=int(np.sum(np.all(last_two_hours <= fraction, axis=1))),
        original_coupled_gate_passes=False, report=report_ref, resource_guard=guard_ref, producer=ref(__file__),
        ordinary_steps=whole["steps"], AD_calls=0, optimization_calls=0,
        guarded_seconds=guard["resource_budget"]["seconds"], host_seconds=time.monotonic() - began)
    with (ROOT / (PREFIX + "-decision.json")).open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
