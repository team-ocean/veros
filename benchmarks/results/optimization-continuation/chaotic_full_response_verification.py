"""Audit retained densities and ensemble uncertainty without another simulation."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np

root = Path(__file__).resolve().parent
parent = root / "chaotic-full-response/result.json"
report = json.loads(parent.read_text())
output = root / "chaotic-full-response-verification.json"
assert not output.exists()
started = time.perf_counter()
assert report["status"] == "passed" and len(report["checks"]) == 40
assert all(item["passed"] for item in report["checks"])
for name, digest in report["source_sha256"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
assert hashlib.sha256(Path(report["producer"]["path"]).read_bytes()).hexdigest() == report["producer"]["sha256"]
guard = root / "chaotic-full-response-guard.json"
terminal = json.loads(guard.read_text())
assert "status" not in terminal and "resource_budget" in terminal
path = Path(report["arrays"]["path"])
assert hashlib.sha256(path.read_bytes()).hexdigest() == report["arrays"]["sha256"]
with np.load(path) as data:
    arrays = {name: data[name] for name in data.files}
exact = np.array([[0, -0.5, -1], [0, 0, -1], [0, 0, 0]])
for size in (64, 128, 256):
    x = np.arange(size) / size
    analytic_density = np.column_stack(
        (np.zeros(size), -np.cos(2 * np.pi * x), -2 * np.cos(2 * np.pi * x) - 2 * np.cos(4 * np.pi * x))
    )
    analytic_source = np.column_stack((np.zeros(size), -np.cos(2 * np.pi * x), -2 * np.cos(4 * np.pi * x)))
    np.testing.assert_allclose(arrays[f"density_{size}_density"], analytic_density, atol=1e-12)
    np.testing.assert_allclose(arrays[f"density_{size}_source"], analytic_source, atol=1e-12)
    for name in ("gradient", "adjoint_gradient"):
        np.testing.assert_allclose(arrays[f"density_{size}_{name}"], exact, atol=1e-12)
checks, precision = [], {}
for row in report["ensembles"]:
    h, epsilon = row["harmonic"], row["epsilon"]
    budget = int(row["samples"] == 64)
    identity = f"h{h}_eps{epsilon}_budget{budget}"
    initial = arrays[identity + "_initial"]
    np.testing.assert_array_equal(
        initial, np.random.default_rng(row["seed"]).uniform(size=(row["ensembles"], row["particles"]))
    )
    derivatives = (arrays[identity + "_plus"] - arrays[identity + "_minus"]) / (2 * epsilon)
    np.testing.assert_array_equal(derivatives, arrays[identity + "_derivatives"])
    mean = derivatives.mean(axis=0)
    error = derivatives.std(axis=0, ddof=1) / np.sqrt(row["ensembles"])
    np.testing.assert_array_equal(mean, row["mean"])
    np.testing.assert_array_equal(error, row["standard_error"])
    expected = exact[:, [1, 2, 4].index(h)]
    np.testing.assert_array_equal(row["infinitesimal_reference"], expected)
    np.testing.assert_allclose(row["finite_step_bias"], np.asarray(row["nonlinear_reference"]) - expected, atol=1e-14)
    assert np.all(abs(mean - row["nonlinear_reference"]) <= 4 * error + 1e-10)
    if epsilon == 0.03:
        assert np.all(abs(mean - expected) <= 3 * error)
        checks.append(
            dict(
                harmonic=h,
                budget=budget,
                maximum_full_response_standard_errors=float(np.max(abs(mean - expected) / error)),
            )
        )
    precision[h, epsilon, budget] = error
ratios = np.concatenate([precision[h, e, 1] / precision[h, e, 0] for h in (2, 4) for e in (0.1, 0.03)])
result = dict(
    status="passed",
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    guard=dict(path=str(guard), sha256=hashlib.sha256(guard.read_bytes()).hexdigest()),
    source_sha256=report["source_sha256"],
    arrays=report["arrays"],
    analytic_densities_verified=[64, 128, 256],
    original_forward_checks_recomputed=8,
    infinitesimal_response_checks=checks,
    median_standard_error_ratio_larger_budget=float(np.median(ratios)),
    seconds=time.perf_counter() - started,
    ocean_steps=0,
    scope="Independent Fourier-density formulas and raw paired-ensemble uncertainty reconstruction. "
    "The finer finite-difference scale contains each exact infinitesimal response within three "
    "standard errors at both sampling budgets. Preserve measured finite-step bias; no ocean "
    "response estimator or matrix cell is certified.",
)
output.write_text(json.dumps(result, indent=2) + "\n")
print(
    json.dumps(
        dict(
            status="passed",
            fine_response_checks=len(checks),
            median_error_ratio=result["median_standard_error_ratio_larger_budget"],
        )
    )
)
