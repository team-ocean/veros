"""Verify the coupled CPU comparison from native states and archived reference."""

import json
import math
from pathlib import Path
import time

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-anisotropic-coupled-cpu-v1"


def endpoint(lane, cuts, dy):
    with np.load(checked(lane["endpoint"])) as data:
        assert data["dx"] == 2500 and data["dy"] == dy and data["dz"] == 25
        expected_y = (np.arange(120000 // dy) + 0.5) * dy
        np.testing.assert_array_equal(data["yt"], expected_y)
        np.testing.assert_array_equal(data["xu"], np.arange(2500, 120001, 2500))
        aperture_y = (expected_y > 40000) & (expected_y < 80000)
        end = {}
        for cut in cuts:
            face = cut // 2500 - 1
            owned = np.zeros_like(data["hfacU"][face])
            owned[aperture_y, -7:] = 1
            np.testing.assert_array_equal(data["hfacU"][face], owned)
            transport = data["u"][face, aperture_y, -7:].ravel() * (dy * 25) / 1e6
            net = math.fsum(transport)
            magnitude = math.fsum(abs(transport))
            east, west = (magnitude + net) / 2, (magnitude - net) / 2
            wet = np.ones_like(data["surface_wet"][:face + 1])
            inside_ridge = (data["xu"][:face + 1] > 60000) & (data["xu"][:face + 1] <= 70000)
            wet[inside_ridge] = aperture_y
            np.testing.assert_array_equal(data["surface_wet"][:face + 1], wet)
            delta = data["surface_pressure_change"][:face + 1]
            storage = math.fsum(delta[wet]) * (2500 * dy) / (75 * 9.81 * 1e6)
            values = np.asarray([east, west, net, min(east, west), storage])
            np.testing.assert_allclose(values, list(lane["sections"][str(cut)].values()), rtol=0, atol=1e-12)
            assert abs(storage + net) <= 1e-5 * max(east, west, abs(storage), 1e-6)
            end[str(cut)] = values[[0, 1, 3]]
    return end


def main():
    began = time.monotonic()
    report_path = ROOT / PREFIX / "result.json"
    guard_path = ROOT / (PREFIX + "-guard.json")
    report = json.loads(report_path.read_text())
    guard = json.loads(guard_path.read_text())
    spec = json.loads(checked(report["specification"]).read_text())
    assert report["status"] == "measured" and guard.get("status") not in ("error", "resource_stop")
    assert report["AD_calls"] == report["optimization_calls"] == 0
    assert report["square"]["steps"] == report["along"]["steps"] == spec["steps_per_grid"]
    assert report["along"]["candidate_first_step_bitwise"]
    fine = endpoint(report["square"], spec["cuts_m"], 2500)
    candidate = endpoint(report["along"], spec["cuts_m"], 5000)
    archived = json.loads(checked(spec["archived_three_sections"]).read_text())["families"]["smooth"]["fine"]["sections"]
    errors = {}
    cutoff = spec["comparison_fraction"]
    for cut, values in candidate.items():
        names = ("eastward", "westward", "paired")
        np.testing.assert_allclose(fine[cut], [archived[cut]["entire"][name] for name in names],
            rtol=0, atol=spec["square_cpu_cuda_abs_sv"])
        assert np.all(fine[cut] > 0)
        relative = np.abs(values - fine[cut]) / fine[cut]
        np.testing.assert_allclose(relative, list(report["endpoint_relative_errors"][cut].values()), rtol=0, atol=1e-12)
        errors[cut] = dict(zip(names, relative, strict=True))
    passed = all(value <= cutoff for row in errors.values() for value in row.values())
    assert passed == report["anisotropic_coupled_screen_passes"]
    result = dict(status="verified_scoped_native_coupled_comparison", endpoint_relative_errors=errors,
        anisotropic_three_section_passes=passed, original_coupled_gate_passes=False, report=ref(report_path),
        producer=ref(__file__), guard=ref(guard_path), ordinary_steps=2 * spec["steps_per_grid"],
        AD_calls=0, optimization_calls=0, guarded_seconds=guard["resource_budget"]["seconds"], host_seconds=time.monotonic() - began)
    with (ROOT / (PREFIX + "-decision.json")).open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
