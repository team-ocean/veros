"""Test saved one-sided profile predictions at the original grid steps."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parent
PREFIX = "fixed-grid-finite-prediction-v1"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(name, digest):
    path = ROOT / name
    assert sha(path) == digest, name
    return json.loads(path.read_text())


def magnitudes(value):
    return np.sqrt(np.sum(value**2, axis=-1))


def long_profiles(entry):
    result = np.asarray(entry["profiles"], dtype=np.longdouble)
    assert result.shape == (2, 2, 4) and np.isfinite(result).all()
    return result


def evaluate(base, tangent, scalar_tangent, responses, target, original, spec):
    scale = np.array(list(original["comparison_units"].values()), dtype=np.longdouble)[:, None, None]
    criteria = original["numerical_criteria"]
    rtol, atol = criteria["FD_rtol"], criteria["FD_atol"]
    q0 = base["coordinate"]
    residual = (long_profiles(base) - target) / scale
    tangent = np.asarray(tangent, dtype=np.longdouble) / scale
    base_score = float(np.mean(residual**2))
    assert np.isclose(base_score, base["value"], rtol=criteria["objective_primal_rtol"], atol=criteria["objective_primal_atol"])
    assert np.isclose(float(2 * np.mean(residual * tangent)), scalar_tangent,
                      rtol=criteria["transpose_rtol"], atol=criteria["transpose_atol"])

    increments = {}
    for step, entry in responses.items():
        assert np.isclose(entry["coordinate"] - q0, step, rtol=0, atol=1e-15)
        assert original["bounds"][0] <= entry["coordinate"] <= original["bounds"][1]
        increment = (long_profiles(entry) - long_profiles(base)) / scale
        score = float(np.mean((residual + increment)**2))
        np.testing.assert_allclose(score, entry["value"], rtol=criteria["objective_primal_rtol"], atol=criteria["objective_primal_atol"])
        increments[step] = increment

    def errors(predicted, actual, step):
        step_measured_score = float(np.mean(actual * (2 * residual + actual)))
        step_predicted_score = float(np.mean(predicted * (2 * residual + predicted)))
        signed = bool(step_predicted_score * step_measured_score > 0)
        group_error = magnitudes((predicted - actual) / step)
        group_budget = atol + rtol * magnitudes(predicted / step)
        score_budget = step * atol + rtol * abs(step_predicted_score)
        relative = group_error / group_budget
        return dict(predicted_score_change=step_predicted_score, observed_score_change=step_measured_score,
                    same_direction=signed, group_error_over_budget=relative.astype(float).tolist(),
                    scalar_error_over_budget=abs(step_predicted_score - step_measured_score) / score_budget,
                    within_comparison_budgets=bool(np.all(relative <= 1) and abs(step_predicted_score - step_measured_score) <= score_budget))

    rows = []
    for test in spec["holdouts"]:
        step = test["test_step"]
        training = test["training_steps"]
        assert all(0 < h < step for h in training)
        # Fit the curvature in secant space, holding the accepted tangent fixed.
        curvature = sum(h * (increments[h] / h - tangent) for h in training) / sum(h**2 for h in training)
        actual = increments[step]
        measured_secant = actual / step
        dot_products = np.sum(tangent * measured_secant, axis=-1)
        norm_squares = np.sum(tangent**2, axis=-1)
        multipliers = dot_products / norm_squares
        projection_residuals = magnitudes(measured_secant - multipliers[..., None] * tangent)
        # Cross-check the residual without forming the projected vector.
        norm_identity = np.sum(measured_secant**2, axis=-1) - dot_products**2 / norm_squares
        np.testing.assert_allclose(projection_residuals**2, norm_identity, rtol=1e-12, atol=1e-20)
        # Any candidate inside the budget has a norm at most ||observed|| + error.
        generous_budget = (atol + rtol * magnitudes(measured_secant)) / (1 - rtol)
        ratios = projection_residuals / generous_budget
        rows.append(dict(step=step, training_steps=training,
                         tangent=errors(step * tangent, actual, step),
                         quadratic=errors(step * (tangent + step * curvature), actual, step),
                         best_groupwise_rescaling_residual_over_generous_budget=ratios.astype(float).tolist(),
                         groups_excluding_any_tangent_rescaling=int(np.count_nonzero(ratios > 1))))
    return dict(base_coordinate=q0, base_score=base_score, holdouts=rows)


def main():
    started = time.monotonic()
    spec_path = ROOT / f"{PREFIX}-specification.json"
    spec = json.loads(spec_path.read_text())
    assert spec["producer_sha256"] == sha(Path(__file__))
    src = {key: load(**item) for key, item in spec["sources"].items()}
    original, audit, candidate, endpoints = (src[name] for name in ("original_spec", "audit", "candidate", "endpoints"))
    reference = src["reference_verification"]
    assert reference["no_candidate_or_AD_reference_dependence"] and reference["reference_horizon_days"] == 30
    target = long_profiles(next(row for row in src["reference"]["samples"] if row["day"] == 30))
    assert original["reference"]["sha256"] == spec["sources"]["reference"]["digest"]
    assert candidate["original"]["sha256"] == spec["sources"]["audit"]["digest"]
    assert candidate["endpoints"]["sha256"] == spec["sources"]["endpoints"]["digest"]
    assert audit["specification"]["sha256"] == spec["sources"]["original_spec"]["digest"]
    assert not src["audit_verification"]["full_profile_and_objective_FD_admission_passes"]
    assert not src["candidate_verification"]["candidate_derivative_admission_passes"]
    assert src["candidate_verification"]["native_and_replay_verified"]
    assert not src["candidate_decision"]["fitting_admitted"]
    assert src["endpoint_verification"]["endpoints"][0]["original_five_percent_target_passes"]
    audit_base = next(row for row in audit["evaluations"] if row.get("label") == "admission-ordinary")
    audit_native, = audit["derivative_audits"]
    audit_responses = {step: next(row for row in audit["evaluations"]
                                 if row["coordinate"] == original["audit_coordinate"] + step) for step in original["FD_scales"]}
    candidate_base = next(row for row in endpoints["trajectories"] if row["coordinate"] == original["bounds"][0])
    candidate_responses = {row["epsilon"]: row["responses"]["plus"] for row in candidate["FD"]}
    native = candidate["candidate_native"]
    result = dict(
        status="evaluated_archived_finite_predictions",
        audit=evaluate(audit_base, audit_native["profile_tangent"], audit_native["JVP"], audit_responses, target, original, spec),
        candidate=evaluate(candidate_base, native["profile_JVP"], native["scalar_JVP"], candidate_responses, target, original, spec),
        new_ocean_steps=0, new_ocean_products=0, new_optimization_calls=0,
        original_fitting_admitted=False, sources=spec["sources"], producer_sha256=spec["producer_sha256"],
        specification_sha256=sha(spec_path), scope=spec["scope"], seconds=time.monotonic() - started,
    )
    with (ROOT / f"{PREFIX}-decision.json").open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
