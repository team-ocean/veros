"""Verify the completed constrained search using only its exact cached evaluations."""

from pathlib import Path
import hashlib
import json
import time

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.inverse import constrained_minimum

root = Path(__file__).resolve().parent
output = root / "constraint-completed-replay.json"
assert not output.exists()
paths = [root / name / "result.json" for name in ("public-tke-terminal-overturning-audit", "public-tke-terminal-constraint-first-trial", "public-tke-terminal-constraint-optimization", "public-tke-terminal-constraint-resume")]
zero, first, original, completed = [json.loads(path.read_text()) for path in paths]
assert completed["completed_constrained_optimization"] and completed["phase"] == "complete"
assert completed["status"] == "failed"
assert hashlib.sha256(Path("benchmarks/ad_demos/inverse.py").read_bytes()).hexdigest() == completed["provenance"]["source_sha256"]["benchmarks/ad_demos/inverse.py"]
assert [row["name"] for row in completed["checks"] if not row["passed"]] == ["minimum-cost stationarity"]
values = {tuple([0.0]*4): zero["value"]}
gradients = {tuple([0.0]*4): (zero["value"], np.asarray(zero["gradient"]))}
for parent in (first, original, completed):
    for row in parent["evaluations"]:
        if row["status"] == "completed":
            values[tuple(row["controls"])] = row["value"]
for parent in (original, completed):
    for row in parent["gradients"]:
        assert row["status"] == "completed" and row["ordinary_endpoint_changed_fields"] == []
        gradients[tuple(row["controls"])] = row["value"], np.asarray(row["gradient"])
progress, requested = [], []


def scalar(z):
    point = tuple(np.asarray(z))
    requested.append(dict(kind="value", controls=list(point)))
    assert point in values, point
    return jnp.asarray(values[point])


def derivative(z):
    point = tuple(np.asarray(z))
    requested.append(dict(kind="gradient", controls=list(point)))
    assert point in gradients, point
    values[point] = gradients[point][0]
    return gradients[point]


started = time.perf_counter()
fit, diagnostic = constrained_minimum(scalar, jnp.zeros(4), on_iteration=progress.append, on_evaluation=progress.append, value_and_grad_fn=derivative)
assert fit.tolist() == completed["metrics"]["minimum_cost_controls"]
assert diagnostic == completed["metrics"]["constrained_optimizer"]
assert progress == completed["progress"]
assert diagnostic["success"] and diagnostic["slack_sv"] >= -1e-5
assert diagnostic["stationarity_residual"] >= 1e-3
assert np.max(abs(np.asarray(diagnostic["complementarity"]))) < 1e-3
record = completed["ordinary_endpoint"]
assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
guard_path = root / "public-tke-terminal-constraint-resume-guard.json"
guard = json.loads(guard_path.read_text())
assert guard["resource_budget"]["seconds"] < guard["resource_budget"]["timeout_seconds"]
write_result(output, dict(status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in [*paths, guard_path]], inverse_source_sha256=hashlib.sha256(Path("benchmarks/ad_demos/inverse.py").read_bytes()).hexdigest(), original_progress_replayed=True, optimizer_diagnostic=diagnostic, controls=fit.tolist(), requested=requested, retained_failed_checks=["minimum-cost stationarity"], scientific_status="failed", completed_case=False, new_ocean_steps=0, seconds=time.perf_counter()-started, scope="Exact cache-only replay of the unchanged original constrained optimizer through its own successful stopping rule. Match every progress entry, chosen control, evaluation count, target and NNLS KKT diagnostic. Preserve the failed stationarity check and separate supplementary finite-difference limitation. This verifies the completed stage, not a minimum, full perturbation case or physical-policy adoption."))
print("Exact completed search replayed; stationarity failure retained")
