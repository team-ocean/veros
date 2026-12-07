"""Audit unchanged-prior responses and the additional annual derivative scales."""

import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np

root = Path(__file__).resolve().parent
output = root / "noisy-annual-scale-verification.json"
assert not output.exists()
started = time.perf_counter()


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"]
    return Path(item["path"])


path = root / "noisy-annual-fixed-scale-probe-gpu/result.json"
report = json.loads(path.read_text())
guard_path = root / "noisy-annual-fixed-scale-probe-gpu-guard.json"
guard = json.loads(guard_path.read_text())
assert report["status"] in ("passed", "failed")
assert "status" not in guard and "stop_reason" not in guard
checked(report["producer"])
spec = json.loads(checked(report["specification"]).read_text())
parent = json.loads(checked(report["parent"]).read_text())
assert parent["status"] == "failed"
assert json.loads(checked(spec["verification"]).read_text())["status"] == "passed"
assert spec["criteria"]["group_rtol"] == 2e-3 and spec["criteria"]["group_atol"] == 1e-8
assert spec["prior_standard_deviations"] == [0.3, 0.3, 0.35]
with zipfile.ZipFile(report["provenance"]["source_snapshot"]) as archive:
    for name, digest in report["provenance"]["source_sha256"].items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        assert parent["provenance"]["source_sha256"][name] == digest
        assert ref(name)["sha256"] == digest
with np.load(checked(parent["linearization"])) as archive:
    baseline, columns, chol = archive["values"], archive["columns"], archive["cholesky"]


def whiten(value):
    return np.linalg.solve(chol, np.asarray(value)[:, :60].reshape(-1))


finite = []
assert len(report["finite_changes"]) == 6
for row in report["finite_changes"]:
    with np.load(checked(row["arrays"])) as archive:
        delta, value = archive["controls"], archive["values"]
    nonzero = np.flatnonzero(delta)
    assert len(nonzero) == 1
    assert abs(delta[nonzero[0]]) == spec["prior_standard_deviations"][nonzero[0]]
    predicted = whiten(np.einsum("c,cto->to", delta, columns))
    achieved = whiten(value - baseline)
    error = float(np.linalg.norm(achieved - predicted) / np.sqrt(180))
    assert np.isclose(error, row["whitened_RMS_prediction_error"], rtol=1e-12, atol=1e-12)
    assert (error <= 0.25) == row["linear_adequacy_screen_passes"]
    finite.append(dict(controls=delta.tolist(), prediction_error_noise_RMS=error,
                       achieved_noise_RMS=float(np.linalg.norm(achieved) / np.sqrt(180))))
controls = []
for control in range(3):
    rows = [row for row in report["derivative_samples"] if row["control"] == control]
    previous_remainder, previous_scale, consecutive, admitted = None, None, 0, False
    samples = []
    for row, epsilon in zip(rows, spec["FD_scales"], strict=False):
        assert row["epsilon"] == epsilon
        with np.load(checked(row["arrays"])) as archive:
            plus, minus = archive["plus"], archive["minus"]
        target = whiten(columns[control])
        difference = whiten((plus - minus) / (2 * epsilon))
        errors = np.linalg.norm((difference - target).reshape(12, 15), axis=1)
        norms = np.linalg.norm(target.reshape(12, 15), axis=1)
        passes = errors <= 1e-8 + 2e-3 * norms
        assert int(passes.sum()) == row["groups_passed"]
        assert np.allclose(errors, row["group_errors"], rtol=1e-10, atol=1e-10)
        remainder = float(max(np.linalg.norm(whiten(plus - baseline) - epsilon * target),
                              np.linalg.norm(whiten(minus - baseline) + epsilon * target)))
        assert np.isclose(remainder, row["remainder_norm"], rtol=1e-10, atol=1e-10)
        order = None if previous_remainder is None or min(previous_remainder, remainder) <= 1e-10 else float(
            np.log(previous_remainder / remainder) / np.log(previous_scale / epsilon))
        consecutive = consecutive + 1 if passes.all() else 0
        resolved = (order is not None and order >= 1.7) or (
            previous_remainder is not None and max(remainder, previous_remainder) <= 1e-10)
        admitted = bool(consecutive >= 2 and resolved)
        samples.append(dict(epsilon=epsilon, groups_passed=int(passes.sum()), remainder=remainder, order=order))
        previous_remainder, previous_scale = remainder, epsilon
    controls.append(dict(control=control, numerical_admission=admitted, samples=samples))
    matching = [item for item in report["checks"] if item["control"] == control]
    if matching:
        assert len(matching) == 1 and matching[0]["two_adjacent_profile_matches_and_Taylor"] == admitted
admitted = all(item["numerical_admission"] for item in controls)
assert admitted == report["numerical_inference_admission"]
assert (report["status"] == "passed") == admitted
if admitted:
    checked(report["truth_response"])
result = dict(status="passed", producer=ref(__file__), parents=[ref(path), ref(guard_path), report["parent"]],
              numerical_inference_admission=admitted, original_finite_scale_gate_retained_failed=True,
              finite_prior_checks=finite, derivative_controls=controls,
              priors_noise_and_physics_unchanged=True, noisy_fit_performed=False, new_ocean_steps=0,
              resource_budget=guard["resource_budget"], seconds=time.perf_counter() - started,
              scope="Independent saved-array norm, Taylor-order and prior-scale reconstruction. Any numerical admission is limited to the tested complete three-column annual Jacobian with its recorded tiny derivative scales. Original finite-scale failures remain failed. Priors and observation errors retain their declared sizes, and noisy inference still requires fitted-point and independent nonlinear prediction checks.")
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(dict(status="passed", numerical_inference_admission=admitted,
                      controls=controls, finite_prior_checks=finite)))
