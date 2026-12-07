"""Verify the rest of the map and the sign of the recomputed TKE update."""

import json
from pathlib import Path
import time

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref

ROOT = Path(__file__).resolve().parent
PREFIX = "global-adjustment-tke-projection-v1"
TOLERANCE = 1e-14


def archive(item):
    with np.load(checked(item), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def negatives(energy, wet):
    negative = (energy < -TOLERANCE) & wet
    return dict(count=int(negative.sum()), minimum_m2_per_s2=float(energy[wet].min()),
        unweighted_deficit_sum=float(np.maximum(-energy[wet], 0).sum()),
        by_level=negative.sum(axis=(0, 1)).tolist())


def main():
    began = time.monotonic()
    report_ref = ref(ROOT / PREFIX / "native.json")
    guard_ref = ref(ROOT / (PREFIX + "-guard.json"))
    report = json.loads(checked(report_ref).read_text())
    guard = json.loads(checked(guard_ref).read_text())
    spec = json.loads(checked(report["specification"]).read_text())
    cause = json.loads(checked(spec["column_decision"]).read_text())
    baseline = json.loads(checked(cause["report"]).read_text())
    parent = json.loads(checked(dict(path=str(ROOT / spec["parent"]), sha256=spec["parent_sha256"])).read_text())
    assert report["status"] == "measured" and guard.get("status") not in ("resource_stop", "error")
    assert report["ordinary_steps"] == 1 and report["AD_calls"] == 0
    assert report["override"]["restored_AST_identical"] and cause["packed_map_replay_bitwise"]
    assert report["columns"] == baseline["columns"] and report["settings"] == baseline["settings"]
    original = archive(baseline["payload"])
    observed = archive(report["payload"])
    # All coefficients, forcing sources and clocks come from independently
    # recomputed native upstream stages. These should be the same.
    untouched = sorted(set(original) - {"input_tke", "rhs", "solution"})
    assert set(observed) == set(original)
    assert all(original[name].tobytes() == observed[name].tobytes() for name in untouched)
    np.testing.assert_array_equal(observed["input_tke"], np.maximum(original["input_tke"], 0))
    per_column = {}
    for i, label in enumerate(("focal", "comparison")):
        wet = observed["water"][i].astype(bool)
        predicted = cause["columns"][label]["column"]["result_if_only_incoming_TKE_is_clipped_m2_per_s2"]
        values = observed["solution"][i, wet]
        np.testing.assert_allclose(values, predicted, rtol=2e-13, atol=TOLERANCE)
        per_column[label] = dict(prediction_maximum_error_m2_per_s2=float(np.max(np.abs(values - predicted))),
            implicit_wet_solution_m2_per_s2=values.tolist())

    prior = archive(parent["restart"])
    current = archive(report["projected_map"])["value"]
    saved_phase = archive(spec["phase_arrays"])
    old = prior["state"]
    template = saved_phase["mask_tke"][2:-2, 2:-2]
    dt = report["settings"]["dt_tracer"]
    ab = np.longdouble(str(report["settings"]["AB_eps"]))
    layout = next(item for item in parent["parents"] if Path(item["path"]).name == "global-seasonal-residual-fields.json")
    fields = json.loads(checked(layout).read_text())["fields"]
    end = 0
    extents = {}
    for field in fields:
        start, end = end, end + field["coordinates"]
        extents[field["field"]] = (slice(start, end), np.longdouble(str(field["physical_scale"])))
    span, scale = extents["tke"]
    span_tendency, scale_tendency = extents["dtke"]
    projected = old.copy()
    projected[span] = np.maximum(0, old[span])
    assert np.count_nonzero(old[span] < 0) == report["input_projection"]["negative_coordinates_replaced"]
    for name in extents:
        region, _ = extents[name]
        if name not in ("dtke", "tke"):
            assert current[region].tobytes() == prior["value"][region].tobytes(), name
    input_tke = projected[span].reshape(*template.shape, 3).astype(np.longdouble) * scale
    assert np.all(input_tke >= 0)
    mapped_tke = current[span].reshape(*template.shape, 3).astype(np.longdouble) * scale
    old_tendency = old[span_tendency].reshape(*template.shape, 3).astype(np.longdouble) * scale_tendency
    new_tendency = current[span_tendency].reshape(*template.shape, 3).astype(np.longdouble) * scale_tendency
    np.testing.assert_allclose(mapped_tke[..., 1:], input_tke[..., :2], rtol=5e-16, atol=0)
    np.testing.assert_allclose(new_tendency[..., 2], old_tendency[..., 1], rtol=5e-16, atol=0)
    delta = dt * ((np.longdouble("1.5") + ab) * new_tendency[..., 1] - (np.longdouble(".5") + ab) * old_tendency[..., 1])
    before = mapped_tke[..., 0] - delta
    assert np.min(before[..., -1][template[..., -1]]) >= -TOLERANCE
    for i, (x, y) in enumerate(report["columns"]):
        wet = template[x, y]
        np.testing.assert_array_equal(wet, observed["water"][i])
        predicted = observed["solution"][i, wet].copy()
        predicted[-1] = max(predicted[-1], 0)
        np.testing.assert_allclose(before[x, y, wet], predicted, rtol=2e-13, atol=TOLERANCE)

    pre = negatives(before, template)
    post = negatives(mapped_tke[..., 0], template)
    result = dict(status="verified_nonnegative_input_projection_replay", source_coefficients_bitwise_at_both_columns=untouched,
        per_column=per_column, projected_input_negative_coordinates=0, pre_advection=pre, final=post,
        projected_packed_map_residual_linf=float(np.max(np.abs(current - projected))),
        original_root_accepted=False, original_physical_gate_passed=False, projected_map_physical_gate_passed=post["count"] == 0,
        ordinary_steps=1, AD_calls=0, optimization_calls=0, report=report_ref, resource_guard=guard_ref, producer=ref(__file__),
        guarded_seconds=guard["resource_budget"]["seconds"], host_seconds=time.monotonic()-began)
    with (ROOT / (PREFIX + "-decision.json")).open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
