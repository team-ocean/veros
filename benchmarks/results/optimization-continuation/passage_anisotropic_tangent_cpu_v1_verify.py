"""Verify the aperture tangent from state perturbations and ordinary native trajectories."""

import json
import math
from pathlib import Path
import time

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-anisotropic-tangent-cpu-v1"
DX, DY, DZ = 2500, 5000, 25
COMPONENTS = ("eastward", "westward", "net", "paired", "storage")


def section_area(depth):
    gap = np.zeros(24)
    gap[8:16] = 1
    layers = np.zeros(32)
    full = int(depth // DZ)
    layers[-full:] = DZ
    layers[-full - 1] = depth - full * DZ
    return np.outer(gap, layers * DY)


def storage(pressure, face):
    wet = np.ones_like(pressure[:face + 1], dtype=bool)
    wet[24:, :8] = False
    wet[24:, 16:] = False
    return math.fsum(pressure[:face + 1][wet]) * DX * DY / (75 * 9.81 * 1e6)


def measure(lane, cuts, depth):
    area = section_area(depth)
    rows, velocities = [], []
    with np.load(checked(lane["endpoint"])) as data:
        assert data["dx"] == DX and data["dy"] == DY and data["dz"] == DZ
        for cut in cuts:
            face = cut // DX - 1
            np.testing.assert_allclose(data["hfacU"][face], area / (DY * DZ), rtol=0, atol=2e-15)
            velocity = data["u"][face]
            east = math.fsum((velocity * area)[velocity > 0]) / 1e6
            west = -math.fsum((velocity * area)[velocity < 0]) / 1e6
            accounted = storage(data["surface_pressure_change"], face)
            rows.append([east, west, east - west, min(east, west), accounted])
            velocities.append(velocity)
    return np.asarray(rows), np.asarray(velocities)


def tangent_from_arrays(result, spec):
    cuts = spec["cuts_m"]
    area = section_area(spec["anchor_depth_m"])
    area_tangent = section_area(spec["anchor_depth_m"] + 1) - area
    tangent, base = [], []
    minimum_wet_speed, pair_slack = [], []
    with np.load(checked(result["tangent_endpoint"])) as data:
        for cut in cuts:
            face = cut // DX - 1
            velocity = data["velocity"][face]
            np.testing.assert_allclose(data["fraction"][face] * DY * DZ, area, rtol=0, atol=1e-10)
            np.testing.assert_allclose(data["fraction_tangent"][face] * DY * DZ, area_tangent, rtol=0, atol=1e-10)
            delta = data["u_tangent"][face] * area + velocity * area_tangent
            assert np.all(delta[(area > 0) & (velocity == 0)] == 0)
            de = math.fsum(delta[velocity > 0]) / 1e6
            dw = -math.fsum(delta[velocity < 0]) / 1e6
            east = math.fsum((velocity * area)[velocity > 0]) / 1e6
            west = -math.fsum((velocity * area)[velocity < 0]) / 1e6
            assert east != west
            paired = de if east < west else dw
            tangent.append([de, dw, de - dw, paired, storage(data["pressure_change_tangent"], face)])
            base.append([east, west, east - west, min(east, west), storage(data["pressure_change"], face)])
            minimum_wet_speed.append(float(np.min(np.abs(velocity[area > 0]))))
            pair_slack.append(abs(east - west))
    return np.asarray(tangent), np.asarray(base), minimum_wet_speed, pair_slack


def main():
    began = time.monotonic()
    report_ref = ref(ROOT / PREFIX / "result.json")
    guard_ref = ref(ROOT / (PREFIX + "-guard.json"))
    report = json.loads(checked(report_ref).read_text())
    guard = json.loads(checked(guard_ref).read_text())
    spec = json.loads(checked(report["specification"]).read_text())
    assert report["status"] == "measured" and guard.get("status") not in ("resource_stop", "error")
    assert report["reverse_calls"] == report["optimization_calls"] == 0
    assert report["initial_AD_calls"] + report["tangent_steps"] + report["terminal_AD_calls"] == spec["budget"]["AD_calls"]
    cuts = spec["cuts_m"]
    depth = spec["anchor_depth_m"]
    tangent, base, wet_speed, pair_slack = tangent_from_arrays(report, spec)
    np.testing.assert_allclose(tangent, report["tangent_derivative_sv_per_m"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(base, report["tangent_value_sv"], rtol=0, atol=1e-12)
    assert np.max(np.abs(tangent[:, 2] + tangent[:, 4])) <= 1e-9
    archive = json.loads(checked(spec["finite_report"]).read_text())
    ordinary_anchor, anchor_velocity = measure(archive["depths"][str(depth)]["along"], cuts, depth)
    np.testing.assert_allclose(base, ordinary_anchor, rtol=0, atol=1e-9)

    comparisons, steps = [], 0
    for radius in spec["FD_scales_m"]:
        endpoints, locked_directions, speed_sign_changes = [], [], []
        for sign in (-1, 1):
            trial_depth = depth + sign * radius
            lane = report["ordinary"][str(trial_depth)]
            assert lane["steps"] == spec["steps_per_grid"]
            assert lane["maximum_CFL"] <= .5 and lane["maximum_inventory_relative_drift"] <= 1e-12
            native, velocity = measure(lane, cuts, trial_depth)
            np.testing.assert_allclose(native, [list(lane["sections"][str(c)].values()) for c in cuts], rtol=0, atol=1e-12)
            assert np.array_equal(native[:, 0] < native[:, 1], base[:, 0] < base[:, 1])
            changed = (np.sign(anchor_velocity) != np.sign(velocity)) & (section_area(depth) > 0)
            speed_sign_changes.append(changed.sum(axis=(1, 2)).tolist())
            signed_flux = velocity * section_area(trial_depth) / 1e6
            locked_directions.append(np.asarray([
                [math.fsum(flux[anchor > 0]), -math.fsum(flux[anchor < 0])]
                for flux, anchor in zip(signed_flux, anchor_velocity, strict=True)]))
            endpoints.append(native)
            steps += lane["steps"]
        fd = (endpoints[1] - endpoints[0]) / (2 * radius)
        errors = abs(fd - tangent)
        passed = np.isclose(fd, tangent, rtol=spec["FD_relative_tolerance"], atol=spec["FD_absolute_tolerance_sv_per_m"])
        locked = (locked_directions[1] - locked_directions[0]) / (2 * radius)
        comparisons.append(dict(radius_m=radius, independently_summed_FD_sv_per_m=fd.tolist(),
            error_sv_per_m=errors.tolist(), pass_by_section=passed.tolist(), wet_velocity_sign_changes=speed_sign_changes,
            directional_difference_from_sign_switching_sv_per_m=(fd[:, :2] - locked).tolist(),
            directional_error_with_anchor_signs_locked_sv_per_m=(locked - tangent[:, :2]).tolist()))
    assert steps == spec["budget"]["maximum_ordinary_steps"]
    passes = all(np.asarray(row["pass_by_section"]).all() for row in comparisons)
    result = dict(status="verified_scoped_native_aperture_tangent_comparison", local_tangent_passes=passes,
        tangent_sv_per_m=tangent.tolist(), sections_m=cuts, observables=COMPONENTS, comparisons=comparisons,
        minimum_anchor_wet_speed_m_per_s=wet_speed, anchor_paired_branch_slack_sv=pair_slack,
        original_coupled_gate_passes=False, report=report_ref, resource_guard=guard_ref, producer=ref(__file__),
        ordinary_steps=steps, tangent_steps=report["tangent_steps"], reverse_calls=0, optimization_calls=0,
        guarded_seconds=guard["resource_budget"]["seconds"], host_seconds=time.monotonic() - began)
    with (ROOT / (PREFIX + "-decision.json")).open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
