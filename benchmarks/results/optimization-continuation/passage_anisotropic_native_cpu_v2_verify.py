"""Audit the paired CPU result with independently constructed section geometry."""

import json
from pathlib import Path
import time

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-anisotropic-native-cpu-v2"


def reconstruct(lane, steps, dx, dy, dz):
    with np.load(checked(lane["raw"])) as native:
        nx, ny, nz = 120000 // dx, 120000 // dy, 800 // dz
        west_columns = 60000 // dx
        y = (np.arange(ny) + 0.5) * dy
        z_bottom = (np.arange(nz) - nz) * dz
        area = dy * dz * ((y[:, None] >= 40000) & (y[:, None] < 80000) & (z_bottom >= -175))
        np.testing.assert_array_equal(native["face_area"], area)
        np.testing.assert_array_equal(native["west_surface_area"], np.full((west_columns, ny), dx * dy))
        assert nx == 2 * west_columns
        assert native["velocity"].shape == (steps, ny, nz)
        assert native["pressure"].shape == (steps + 1, west_columns, ny)
        assert native["gravity"] == 9.81 and native["dt_seconds"] == 75
        assert not np.any(native["pressure"][0])

        velocity = native["velocity"].reshape(steps, -1).astype(np.longdouble)
        east = np.maximum(velocity, 0) @ area.ravel()
        west = np.maximum(-velocity, 0) @ area.ravel()
        basin_volume_change = np.diff(native["pressure"].astype(np.longdouble), axis=0).sum(axis=(1, 2)) * (dx * dy)
        storage = basin_volume_change / (np.longdouble(native["gravity"]) * np.longdouble(native["dt_seconds"]))
        values = np.column_stack((east, west, east - west, np.minimum(east, west), storage)) / 1e6
        np.testing.assert_allclose(values, native["flow"], rtol=0, atol=1e-12)
    return values


def main():
    began = time.monotonic()
    report_ref = ref(ROOT / PREFIX / "result.json")
    guard_ref = ref(ROOT / (PREFIX + "-guard.json"))
    report = json.loads(checked(report_ref).read_text())
    guard = json.loads(checked(guard_ref).read_text())
    spec = json.loads(checked(report["specification"]).read_text())
    steps = spec["steps_per_grid"]
    assert report["status"] == "verified" and report["stage"] == "complete"
    assert guard.get("status") not in ("resource_stop", "error")
    assert report["AD_calls"] == report["optimization_calls"] == 0
    assert report["square"]["steps"] == report["along"]["steps"] == steps
    assert report["along"]["first_step_matches_cpu_preflight_bitwise"]
    target, candidate = [reconstruct(report[name], steps, *spacing)
        for name, spacing in zip(("square", "along"), spec["spacings_m"], strict=True)]
    parent = json.loads(checked(spec["parent"]).read_text())
    reference = next(row for row in parent["runs"] if row["horizontal_refinement"] == 4)
    other_backend = np.asarray([sample["flow_sv"] for sample in reference["samples"]])
    replay = float(np.max(np.abs(target - other_backend)))
    assert replay <= spec["square_cpu_cuda_abs_sv"]
    for lane in (target, candidate):
        scale = np.maximum(1e-6, np.maximum(np.maximum(lane[:, 0], lane[:, 1]), np.abs(lane[:, 4])))
        assert np.all(np.abs(lane[:, 2] + lane[:, 4]) <= 1e-5 * scale)

    keep = [0, 1, 3]
    assert np.all(target[-96:, keep] > 0)
    endpoint = np.abs(candidate[-1, keep] / target[-1, keep] - 1)
    left, right = [row[-96:, keep].reshape(2, 48, 3).sum(axis=1) for row in (candidate, target)]
    integral = np.abs(left / right - 1)
    heldout = np.abs(candidate[-96:, keep] / target[-96:, keep] - 1)
    max_heldout = float(np.max(heldout))
    fraction = spec["comparison_fraction"]
    passed = bool(np.all(endpoint <= fraction))
    compared = report["relative_to_native_cpu_square"]
    assert passed == compared["endpoint_passes"]
    np.testing.assert_allclose(endpoint, compared["endpoint_relative_errors"], rtol=0, atol=1e-14)
    np.testing.assert_allclose(integral, compared["heldout_hour_integrated_relative_errors"], rtol=0, atol=1e-14)
    heldout_pass_count = int(np.sum(np.all(heldout <= fraction, axis=1)))
    assert heldout_pass_count == compared["heldout_pass_count"]

    decision = dict(status="verified_native_prescribed_density_comparison", endpoint_passes=passed,
        endpoint_relative_errors=endpoint.astype(float).tolist(), maximum_heldout_relative_error=max_heldout,
        heldout_pass_count=heldout_pass_count, heldout_hour_integrated_relative_errors=integral.astype(float).tolist(),
        square_cpu_cuda_maximum_absolute_difference_sv=replay,
        original_coupled_gate_passes=False, report=report_ref, resource_guard=guard_ref, producer=ref(__file__),
        ordinary_steps=2 * steps, AD_calls=0, optimization_calls=0,
        guarded_seconds=guard["resource_budget"]["seconds"], host_seconds=time.monotonic() - began)
    output = ROOT / (PREFIX + "-decision.json")
    with output.open("x") as stream:
        json.dump(decision, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
