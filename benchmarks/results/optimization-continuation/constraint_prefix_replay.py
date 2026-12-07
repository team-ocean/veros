"""Replay the original constrained solver until its interrupted ordinary trial."""

from pathlib import Path
import hashlib
import json
import time

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.inverse import constrained_minimum
from benchmarks.ad_demos.__main__ import write_result

root = Path(__file__).resolve().parent
output = root / "constraint-prefix-replay.json"
assert not output.exists()
started = time.perf_counter()
paths = [root / name / "result.json" for name in (
    "public-tke-terminal-overturning-audit", "public-tke-terminal-constraint-first-trial",
    "public-tke-terminal-constraint-optimization",
)]
zero, first, parent = [json.loads(path.read_text()) for path in paths]
assert all(row["status"] == "completed" for row in parent["gradients"])
assert parent["evaluations"][-1]["status"] == "running"
values = {tuple([0.0] * 4): zero["value"]}
gradients = {tuple([0.0] * 4): (zero["value"], np.asarray(zero["gradient"]))}
for row in [*first["evaluations"], *parent["evaluations"]]:
    if row["status"] == "completed":
        values[tuple(row["controls"])] = row["value"]
for row in parent["gradients"]:
    gradients[tuple(row["controls"])] = row["value"], np.asarray(row["gradient"])
progress, requested = [], []


class MissingValue(Exception):
    pass


def scalar(z):
    point = tuple(np.asarray(z))
    requested.append(dict(kind="value", controls=list(point)))
    if point not in values:
        assert list(point) == parent["evaluations"][-1]["controls"]
        raise MissingValue
    return jnp.asarray(values[point])


def derivative(z):
    point = tuple(np.asarray(z))
    requested.append(dict(kind="gradient", controls=list(point)))
    assert point in gradients, point
    # A fresh recorded adjoint replaced the ordinary cached scalar at this call.
    values[point] = gradients[point][0]
    return gradients[point]


try:
    constrained_minimum(scalar, jnp.zeros(4), on_iteration=progress.append, on_evaluation=progress.append, value_and_grad_fn=derivative)
except MissingValue:
    assert progress == parent["progress"]
else:
    raise AssertionError("The original interrupted trial was not requested")
write_result(output, dict(
    status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    inverse_source_sha256=hashlib.sha256(Path("benchmarks/ad_demos/inverse.py").read_bytes()).hexdigest(),
    original_progress_replayed=True, progress=progress, requested=requested,
    interrupted_next_control=parent["evaluations"][-1]["controls"],
    retained_adjoint_count=len(parent["gradients"]), new_ocean_steps=0,
    completed_case=False, seconds=time.perf_counter() - started,
))
