"""Replay the original initial-state search using its complete cached evaluations."""

from pathlib import Path
import hashlib
import json
import time
import zipfile

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.common import descend

root = Path(__file__).resolve().parent
output = root / "initial-heat-optimization-verification-current.json"
assert not output.exists()
started = time.perf_counter()
evidence = []


def bound(record):
    path = Path(record["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], path
    evidence.append(record)
    return path


def read(name):
    path = root / name / "result.json"
    return json.loads(bound(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())).read_text())


parent = read("public-tke-terminal-initial-optimization")
finer = read("public-tke-initial-selected-point-finer")
assert parent["status"] == finer["status"] == "passed"
assert parent["completed_initial_optimization"] and not parent["completed_case"]
assert not finer["completed_case"] and finer["new_ad_products"] == 0
assert len(parent["checks"]) == 9 and all(item["passed"] for item in parent["checks"])
assert parent["config"] == finer["config"]
for report in (parent, finer):
    bound(report["producer"])
    for record in report["parents"]:
        bound(record)
    provenance = report["provenance"]
    source_path = Path(provenance["source_snapshot"])
    bound(dict(path=str(source_path), sha256=hashlib.sha256(source_path.read_bytes()).hexdigest()))
    with zipfile.ZipFile(source_path) as source:
        for name, digest in provenance["source_sha256"].items():
            assert hashlib.sha256(source.read(name)).hexdigest() == digest, name
    for name in ("common", "finite_response"):
        path = Path("benchmarks/ad_demos") / (name + ".py")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == provenance["source_sha256"][str(path)]

preflight = json.loads(Path(parent["parents"][1]["path"]).read_text())
values = {(0.0, 0.0): 0.0}
gradients = {(0.0, 0.0): (0.0, jnp.asarray(preflight["negative_heat_initial_gradient"]))}
for row in parent["evaluations"]:
    assert row["status"] == "completed" and row["step"] == 3600
    with np.load(bound(row["endpoint"])) as data:
        assert data["failure_code"] == 0
    values[tuple(row["controls"])] = row["value"]
for row in parent["gradients"]:
    assert row["status"] == "completed" and row["step"] == 3600
    assert row["ordinary_endpoint_changed_fields"] == []
    for record in row["snapshots"]:
        bound(record)
    with np.load(bound(row["observation_jacobian"])) as data:
        heat_index = data["values"].shape[-1] - 4
        assert np.array_equal(-data["jacobian"][:, -1, heat_index], row["gradient"])
    gradients[tuple(row["controls"])] = row["value"], jnp.asarray(row["gradient"])

def cached(table, point):
    # CPU and GPU norm/projection arithmetic can differ by a few ulps.
    matches = [value for key, value in table.items() if np.allclose(key, point, rtol=0, atol=1e-14)]
    assert len(matches) == 1, np.asarray(point)
    return matches[0]


def equivalent(actual, expected):
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(equivalent(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(equivalent(a, b) for a, b in zip(actual, expected))
    if isinstance(expected, float):
        return bool(np.isclose(actual, expected, rtol=1e-14, atol=1e-14))
    return actual == expected


diagnostic, progress = {}, []
fit, history = descend(
    lambda z: jnp.asarray(cached(values, z)),
    jnp.zeros(2),
    iterations=8,
    radius=1,
    diagnostics=diagnostic,
    on_iteration=progress.append,
    value_and_grad_fn=lambda z: cached(gradients, z),
)
assert equivalent(fit.tolist(), parent["metrics"]["initial_perturbation"])
assert history == parent["metrics"]["initial_perturbation_history"]
assert equivalent(diagnostic, parent["metrics"]["initial_perturbation_optimizer"])
assert equivalent(progress, parent["progress"])
assert diagnostic["stopping"] == "backtracking_exhausted"
assert diagnostic["projected_gradient_norm"] > diagnostic["gradient_tolerance"]
point, gradient = np.asarray(finer["point"]), np.asarray(finer["gradient"])
direction = -gradient + point @ gradient * point
direction /= np.linalg.norm(direction)
assert np.allclose(direction, finer["direction"], rtol=0, atol=1e-15)
assert np.isclose(gradient @ direction, finer["derivative"], rtol=0, atol=1e-14)
assert finer["point"] == fit.tolist()
assert np.array_equal(gradient, gradients[tuple(point)][1])
remainders, matches = [], []
for sample in finer["samples"]:
    epsilon = sample["epsilon"]
    fd = (sample["plus"] - sample["minus"]) / (2 * epsilon)
    assert fd == sample["derivative"]
    passed = bool(np.isclose(fd, finer["derivative"], rtol=2e-3, atol=1e-8))
    assert passed == sample["passed"]
    matches.append(passed)
    remainder = abs(sample["plus"] - finer["value"] - epsilon * finer["derivative"])
    assert remainder == sample["remainder"]
    remainders.append(remainder)
for record in finer["snapshots"]:
    bound(record)
orders = [
    np.log(a / b) / np.log(x["epsilon"] / y["epsilon"])
    for a, b, x, y in zip(remainders[:-1], remainders[1:], finer["samples"][:-1], finer["samples"][1:])
    if a > 1e-13 and b > 1e-13
]
assert sum(matches) >= 2
assert any(1.7 < order < 2.3 for order in orders) or max(remainders) <= 1e-9 * max(1, abs(finer["value"]))
write_result(
    output,
    dict(
        status="passed",
        producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        evidence=evidence,
        original_search_replayed=True,
        cpu_gpu_coordinate_replay_atol=1e-14,
        original_checks_preserved=9,
        selected_point_scale_matches=sum(matches),
        projected_gradient_norm=diagnostic["projected_gradient_norm"],
        minimum_certified=False,
        completed_initial_optimization=True,
        completed_case=False,
        new_ocean_steps=0,
        seconds=time.perf_counter() - started,
    ),
)
