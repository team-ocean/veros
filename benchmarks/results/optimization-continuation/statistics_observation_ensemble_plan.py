"""Recover the original 64 posterior controls without repeating native derivatives."""

from pathlib import Path
import ast
import hashlib
import json
import time
import zipfile
import numpy as np
from scipy.stats import chi2
from benchmarks.ad_demos.inverse import observation_covariance

root = Path(__file__).resolve().parent
paths = [root / name for name in ("statistics-observation/result.json", "statistics-information-bound.json")]
case, bound = (json.loads(path.read_text()) for path in paths)
assert case["status"] == "error" and len(case["checks"]) == 20
output = root / "statistics-observation-ensemble-plan.json"
arrays_path = root / "statistics-observation-ensemble-plan.npz"
assert not output.exists() and not arrays_path.exists()
started = time.perf_counter()
with zipfile.ZipFile(case["provenance"]["source_snapshot"]) as archive:
    before, after = (
        ast.parse(raw)
        for raw in (archive.read("benchmarks/ad_demos/inverse.py"), Path("benchmarks/ad_demos/inverse.py").read_bytes())
    )
    function = lambda tree: next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "observation_covariance"
    )
    assert ast.dump(function(before)) == ast.dump(function(after))
matrix = np.asarray(bound["metrics"]["full_moment_jacobian"])[bound["metrics"]["candidate_rows"]]
gradient = np.asarray(bound["checks"][0]["detail"]["expected"])
covariance, selected = np.eye(gradient.size), []
variances = [float(gradient @ covariance @ gradient)]
for _ in range(12):
    candidates = [
        observation_covariance(matrix, selected + [index])[0] if index not in selected else None
        for index in range(matrix.shape[0])
    ]
    reductions = [
        variances[-1] - gradient @ candidate @ gradient if candidate is not None else -np.inf
        for candidate in candidates
    ]
    index = int(np.argmax(reductions))
    covariance = candidates[index]
    selected.append(index)
    variances.append(float(gradient @ covariance @ gradient))
original = next(check for check in case["checks"] if check["name"] == "future-transport variance reduced by 20%")
assert not original["passed"] and np.array_equal(variances, original["detail"])
controls = 0.01 * np.random.default_rng(27).normal(size=(64, gradient.size)) @ np.linalg.cholesky(covariance).T
indices = [2, 4, 6, 8, 9]
full = np.zeros((64, 16))
full[:, indices] = controls
retained = [row for row in case["forward_evaluations"] if row["seed"] == 71 and row["doubled"]]
assert len(retained) == 9 and np.array_equal(full[:9], [row["full_controls"] for row in retained])
statistics = np.asarray([row["statistics"] for row in retained])
prediction = statistics[:, 0, 19]
bounds = 1e-4 * variances[-1] * chi2.ppf([0.025, 0.975], 63) / 63
np.savez_compressed(
    arrays_path,
    controls=controls,
    full_controls=full,
    covariance=covariance,
    target_gradient=gradient,
    selected=selected,
    variances=variances,
    retained_statistics=statistics,
    retained_predictions=prediction,
    confidence_bounds=bounds,
)
report = dict(
    status="passed",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    arrays=dict(path=str(arrays_path), sha256=hashlib.sha256(arrays_path.read_bytes()).hexdigest()),
    retained_samples=9,
    remaining_samples=55,
    selected_indices=selected,
    exact_control_prefix=True,
    exact_variance_history=True,
    remaining_control_indices=list(range(9, 64)),
    ocean_steps=0,
    partial_variance_lower_bound=float(np.sum((prediction - prediction.mean()) ** 2) / 63),
    complete_ensemble_confidence_bounds=bounds.tolist(),
    seconds=time.perf_counter() - started,
    scope="Reconstruct the original greedy covariance, all 64 seeded posterior controls and confidence "
    "bounds from source-bound retained derivative data. The entire variance history and first nine "
    "full control vectors match bit for bit. No fit, derivative, root solve or forward climate is repeated. "
    "The 20% information target remains excluded; completing the nonlinear ensemble is a separate gate.",
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(status=report["status"], exact_prefix=True, remaining=55, ocean_steps=0)))
