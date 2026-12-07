"""Reconstruct native transport and storage from the saved primitive fields."""

import json
from pathlib import Path
import sys
import time

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent


def transport(archive):
    velocity = archive["velocity"].astype(np.longdouble)
    area = archive["face_area"].astype(np.longdouble)
    west_area = archive["west_surface_area"].astype(np.longdouble)
    pressure = archive["pressure"].astype(np.longdouble)
    timestep = np.longdouble(archive["dt_seconds"])
    gravity = np.longdouble(archive["gravity"])
    east = (np.maximum(velocity, 0) * area).sum(axis=(1, 2)) / 1e6
    west = (np.maximum(-velocity, 0) * area).sum(axis=(1, 2)) / 1e6
    storage = (np.diff(pressure, axis=0) * west_area).sum(axis=(1, 2)) / (gravity * timestep * 1e6)
    return np.column_stack((east, west, east - west, np.minimum(east, west), storage))


def comparison(candidate, parent, fraction):
    fine = next(row for row in parent["runs"] if row["horizontal_refinement"] == 4)
    indices = [0, 1, 3]
    target = np.asarray([sample["flow_sv"] for sample in fine["samples"]], dtype=np.longdouble)[:, indices]
    values = candidate[:, indices]
    assert values.shape == target.shape == (192, 3)
    assert np.all(target[-96:] > 0)

    def errors(actual, expected):
        return np.abs(actual - expected) / expected

    endpoint = errors(values[-1], target[-1])
    heldout = errors(values[-96:], target[-96:])
    integrated = [errors(values[period:period + 48].sum(axis=0), target[period:period + 48].sum(axis=0))
        for period in (96, 144)]
    return dict(candidate_end_sv=values[-1].astype(float).tolist(), reference_end_sv=target[-1].astype(float).tolist(),
        endpoint_relative_errors=endpoint.astype(float).tolist(), endpoint_passes=bool(np.all(endpoint <= fraction)),
        heldout_pass_count=int(np.sum(np.all(heldout <= fraction, axis=1))),
        heldout_hour_integrated_relative_errors=[row.astype(float).tolist() for row in integrated],
        last_two_hour_integrals_pass=bool(np.all(np.asarray(integrated) <= fraction)))


def main():
    began = time.monotonic()
    device = sys.argv[1]
    assert device in ("cpu", "gpu")
    experiment = ROOT / f"passage-anisotropic-native-v1-{device}"
    report_path = experiment / "result.json"
    found = json.loads(report_path.read_text())
    spec = json.loads(checked(found["specification"]).read_text())
    guard_path = experiment.with_name(experiment.name + "-guard.json")
    guard = json.loads(guard_path.read_text())
    budget = spec["budget"]
    assert found["status"] == "measured" and guard.get("status") not in ("resource_stop", "error")
    for field in ("coupled_steps", "prescribed_steps", "pressure_evaluations"):
        assert found[field] == budget[field], field
    assert found["AD_calls"] == found["optimization_calls"] == 0
    assert all(found["first_step_bitwise_parity"].values())
    with np.load(checked(found["transport_fields"])) as archive:
        reconstructed = transport(archive)
        observed = archive["flow"]
        assert reconstructed.shape == observed.shape == (budget["prescribed_steps"], 5)
    discrepancy = np.abs(reconstructed - observed).max(axis=0)
    assert np.all(discrepancy <= 1e-12), discrepancy
    closure = abs(reconstructed[:, 2] + reconstructed[:, 4])
    scale = np.maximum(1e-6, np.maximum(abs(reconstructed[:, 4]), reconstructed[:, :2].max(axis=1)))
    assert np.all(closure <= 1e-5 * scale)
    decision = dict(status="verified_native_cpu_preflight" if device == "cpu" else "verified_native_gpu_trajectory",
        report=ref(report_path), guarded_worker=ref(guard_path), producer=ref(__file__),
        independently_reconstructed_max_abs_errors_sv=discrepancy.astype(float).tolist(),
        independently_reconstructed_max_storage_residual_sv=float(closure.max()),
        first_flow_sv=reconstructed[0].astype(float).tolist(),
        original_coupled_gate_passes=False, four_hour_comparison_run=device == "gpu",
        coupled_steps=found["coupled_steps"], prescribed_steps=found["prescribed_steps"],
        guard_seconds=guard["resource_budget"]["seconds"])
    if device == "gpu":
        parent = json.loads(checked(spec["parent"]).read_text())
        decision["fixed_density_comparison"] = comparison(reconstructed, parent, spec["comparison"]["fraction"])
    decision["host_seconds"] = time.monotonic() - began
    output = experiment.with_name(experiment.name + "-decision.json")
    with output.open("x") as stream:
        json.dump(decision, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
