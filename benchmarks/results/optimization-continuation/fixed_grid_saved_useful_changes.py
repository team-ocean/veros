"""Compare saved original thirty-day finite responses with local predictions."""

import hashlib
import json
import math
from pathlib import Path
import time
import traceback

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "fixed-grid-saved-useful-changes-specification.json"
OUTPUT = ROOT / "fixed-grid-saved-useful-changes.json"


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


def flatten(value):
    if isinstance(value, list):
        return [entry for item in value for entry in flatten(item)]
    return [value]


def score(profiles, target):
    values = flatten(profiles)
    reference = flatten(target)
    return math.fsum(((value - expected) / (.05 if index < 8 else .02))**2 for index, (value, expected) in enumerate(zip(values, reference))) / 16


def run():
    start = time.perf_counter()
    spec = json.loads(SPEC.read_text())
    original = json.loads(checked(spec["original"]).read_text())
    radius = json.loads(checked(spec["radius"]).read_text())
    verification = json.loads(checked(spec["verification"]).read_text())
    original_spec = json.loads(checked(original["specification"]).read_text())
    assert verification["status"] == "passed" and verification["narrow_original_admission_passes"]
    assert original["status"] == "failed" and radius["two_scale_original_FD_admission_passes"]
    assert original_spec["bounds"] == [-.25, .25]
    assert original_spec["scientific_criterion"]["relative_frozen_reference_score_reduction"] == .05
    assert all(ref(name)["sha256"] == digest for name, digest in original["provenance"]["source_sha256"].items())
    target = radius["reference_target"]
    scientific_baseline = next(row for row in original["evaluations"] if row["coordinate"] == 0.)
    linearization = next(row for row in original["evaluations"] if row.get("label") == "admission-ordinary")
    audit = original["derivative_audits"][0]
    assert linearization["coordinate"] == .05
    gradient = audit["JVP"]
    p0, dp = flatten(linearization["profiles"]), flatten(audit["profile_tangent"])
    target_flat = flatten(target)
    rows, seen = [], {}
    for source, entries in ((spec["original"], original["evaluations"]), (spec["radius"], radius["trajectories"])):
        for index, entry in enumerate(entries):
            coordinate, value = float(entry["coordinate"]), float(entry["value"])
            assert -.25 <= coordinate <= .25 and math.isfinite(value)
            reconstructed = score(entry["profiles"], target)
            assert math.isclose(reconstructed, value, rel_tol=1e-10, abs_tol=1e-9)
            delta = coordinate - .05
            actual = value - linearization["value"]
            predicted = gradient * delta
            residual = actual - predicted
            linear_profile_score = math.fsum(((p0[i] + delta * dp[i] - target_flat[i]) / (.05 if i < 8 else .02))**2 for i in range(16)) / 16
            key = coordinate.hex()
            duplicate = key in seen
            if duplicate:
                assert entry["profiles"] == seen[key]["profiles"] and value == seen[key]["value"]
            else:
                seen[key] = entry
            rows.append(dict(source=source, entry_index=index, coordinate=coordinate, duplicate_coordinate=duplicate,
                             value=value, independently_reconstructed_score=reconstructed, coordinate_delta=delta,
                             actual_score_change=actual, first_order_predicted_score_change=predicted, prediction_residual=residual,
                             prediction_residual_relative_to_achieved_change=None if actual == 0 else abs(residual / actual),
                             prediction_residual_fraction_of_five_percent_scientific_effect=abs(residual) / (.05 * scientific_baseline["value"]),
                             score_of_linearly_predicted_profiles=linear_profile_score,
                             relative_improvement_from_original_coordinate_zero=1 - value / scientific_baseline["value"],
                             original_five_percent_target_passes=1 - value / scientific_baseline["value"] >= .05,
                             achieved_decrease_from_linearization=actual < 0,
                             predicted_and_achieved_change_same_sign=(actual == predicted == 0) or actual * predicted > 0))
    assert len(rows) == 13 and len(seen) == 12
    # No asymptotic or new pass criterion is inferred from these saved trial steps.
    best = min(rows, key=lambda row: row["value"])
    return dict(status="measured", producer=ref(__file__), specification=ref(SPEC), parents=[spec["original"], spec["radius"], spec["verification"]],
                scientific_baseline_coordinate=0., scientific_baseline_value=scientific_baseline["value"],
                linearization_coordinate=.05, linearization_value=linearization["value"], native_scalar_gradient=gradient,
                original_bounds=original_spec["bounds"], original_target_relative_reduction=.05,
                trials=rows, best_saved_trial=best, all_original_larger_scale_failures=radius["preserved_larger_scales"],
                endpoint_bound_trials_completed=False, optimization_performed=False, fitted_point_verified=False,
                new_ocean_steps=0, new_AD_calls=0, new_optimizer_calls=0, seconds=time.perf_counter() - start,
                scope=spec["scope"])


if __name__ == "__main__":
    assert not OUTPUT.exists(), "Preserve earlier evidence"
    try:
        result = run()
    except Exception as error:
        result = dict(status="failed", producer=ref(__file__), error=repr(error), traceback=traceback.format_exc())
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(status=result["status"], output=str(OUTPUT))))
