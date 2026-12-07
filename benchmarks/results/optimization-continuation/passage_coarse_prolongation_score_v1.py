"""Score the frozen coarse-only prediction against archived fine evidence."""

import json
from pathlib import Path
import time

import numpy as np

from passage_coarse_prolongation_v1 import GEOMETRY, PREFIX, refine_geometry, save
from passage_transport_attribution_v1 import LD, ROOT, arrays, digest, load
from passage_transport_history_v1 import report_errors, section_series


def compare(candidate, measured, area):
    def report(predicted, actual):
        norm = np.sum(actual**2 * area)
        predicted_norm = np.sum(predicted**2 * area)
        relative = np.sqrt(np.sum((predicted - actual)**2 * area) / norm)
        projection = np.sum(predicted * actual * area)
        return dict(relative_error=float(relative), norm_ratio=float(np.sqrt(predicted_norm / norm)),
                    cosine=float(projection / np.sqrt(norm * predicted_norm)) if predicted_norm else None)

    return dict(full_history=report(candidate, measured), endpoint=report(candidate[-1], measured[-1]))


def main():
    started = time.monotonic()
    spec_path = ROOT / f"{PREFIX}-specification.json"
    spec = json.loads(spec_path.read_text())
    prediction = ROOT / PREFIX
    gate_path = ROOT / f"{PREFIX}-predictor-guard.json"
    score_spec = json.loads((prediction / "scoring-specification.json").read_text())
    assert digest(Path(__file__)) == score_spec["scorer_sha256"]
    for path in (spec_path, gate_path, prediction / "prediction.json", prediction / "prediction.npz"):
        assert score_spec["sources"][path.name] == digest(path)
    metadata = json.loads((prediction / "prediction.json").read_text())
    gate = json.loads(gate_path.read_text())
    assert not gate.get("returncode") and not gate.get("stop_reason")
    assert metadata["status"] == "frozen_coarse_only_predictor" and metadata["fine_velocity_reads"] == 0
    assert metadata["specification_sha256"] == digest(spec_path) and metadata["output_sha256"] == digest(prediction / "prediction.npz")
    native = load(spec["native_case"])
    decision = load(spec["archive_decision"])
    storage_check, storage_oracle = (load(spec[name]) for name in ("storage_check", "storage_comparison"))
    assert storage_check["sources"][Path(spec["storage_comparison"]["path"]).name] == spec["storage_comparison"]["sha256"]
    storage_spec = load(dict(path="passage-transport-storage-v1-specification.json", sha256=storage_oracle["specification_sha256"]))
    history = load(storage_spec["history"])
    coarse, fine = native["runs"]
    with arrays(coarse["initial"]) as data:
        generated = refine_geometry({name: data[name] for name in GEOMETRY})
    with arrays(fine["initial"]) as data:
        for name in GEOMETRY:
            np.testing.assert_array_equal(generated[name], data[name], err_msg=name)
    with np.load(prediction / "prediction.npz", allow_pickle=False) as predicted, arrays(decision["fields"][0]) as full:
        area = predicted["area"]
        np.testing.assert_array_equal(area, full["h2-area"])
        maximum_control_error = float(np.max(abs(predicted["coarse"] - full["h2-AB-directional"])))
        np.testing.assert_allclose(predicted["coarse"], full["h2-AB-directional"], atol=2e-24, rtol=2e-10)
        estimates = {name: predicted[name] for name in ("same_field", "normal_footprint")}
    with arrays(decision["fields"][1]) as operator, arrays(decision["fields"][2]) as footprint:
        measured = dict(same_field=operator["AB-same-field-operator"],
                        normal_footprint=footprint["AB-normal-footprint"],
                        common_footprint=footprint["AB-common-footprint-remainder"])
        np.testing.assert_allclose(measured["normal_footprint"] + measured["common_footprint"], measured["same_field"],
                                   atol=2e-24, rtol=2e-10)
    estimates["common_footprint"] = estimates["same_field"] - estimates["normal_footprint"]
    wet = area > 0
    width = area.sum(axis=-1, keepdims=True)
    dt = LD(spec["dt_seconds"])

    def cumulative(accel):
        velocity = np.cumsum(dt * accel.sum(axis=1), axis=0)
        mean = (velocity * area).sum(axis=-1, keepdims=True) / np.where(width > 0, width, 1)
        return (velocity - mean) * wet

    predicted_shear = {name: cumulative(value) for name, value in estimates.items()}
    measured_shear = {name: cumulative(value) for name, value in measured.items()}
    field_errors = {name: compare(value, measured_shear[name], area) for name, value in predicted_shear.items()}
    face = 6 * coarse["horizontal_refinement"] + 1
    with arrays(coarse["work_velocity_archive"]) as data:
        velocity = np.stack([data[f"u-{i:03d}"][face, 2:-2].astype(LD) for i in range(spec["steps"])])
    storage = np.asarray([[s["flow_sv"][4] for s in row["samples"]] for row in (coarse, fine)], dtype=LD)
    mean_shift = ((storage[0] - storage[1]) / area.sum() * 1e6)[:, None, None] * wet
    target = np.asarray(history["fine_transport_sv"], dtype=LD)
    observations = section_series(velocity + predicted_shear["same_field"] + mean_shift, area)
    oracle = section_series(velocity + measured_shear["same_field"] + mean_shift, area)
    np.testing.assert_allclose(oracle, storage_oracle["transport_sv"]["same_field_shear_and_storage"], atol=2e-12, rtol=2e-10)
    summary = report_errors(observations, target, spec["comparison_fraction"], spec["block_steps"])
    endpoint = abs(observations[-1] - target[-1]) / target[-1]
    summary["endpoint_relative_errors"] = endpoint.astype(float).tolist()
    summary["endpoint_and_all_hours_pass"] = bool(max(endpoint) <= spec["comparison_fraction"] and all(
        max(block["integrated_relative_errors"]) <= spec["comparison_fraction"] for block in summary["blocks"]))
    result = dict(status="scored_coarse_only_predictor", coarse_operator_max_error=maximum_control_error,
                  geometry_fields_verified=len(GEOMETRY), shear_errors=field_errors, predicted_transport_summary=summary,
                  predicted_transport_sv=observations.astype(float).tolist(), new_ocean_steps=0, new_ocean_products=0,
                  specification_sha256=digest(spec_path), predictor_sha256=metadata["output_sha256"],
                  scoring_specification_sha256=digest(prediction / "scoring-specification.json"),
                  scope=spec["scope"], seconds=time.monotonic() - started)
    save(ROOT / f"{PREFIX}-decision.json", result)


if __name__ == "__main__":
    main()
