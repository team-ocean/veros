"""Bind the stopped search and reconstruct its saved endpoint secants."""

from pathlib import Path
import copy
import hashlib
import json
import time

import numpy as np
from benchmarks.ad_demos.__main__ import write_result

root = Path(__file__).resolve().parent
output = root / "constraint-cost-start-field-verification.json"
assert not output.exists()
started = time.perf_counter()
evidence = []


def bound(record):
    path = Path(record["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], path
    evidence.append(record)
    return path


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(path):
    return json.loads(bound(reference(path)).read_text())


fd = read(root / "public-tke-constraint-cost-start-last-scale/result.json")
tangent = read(root / "public-tke-constraint-cost-start-tangent/result.json")
stop = read(root / "constraint-numerical-gate-stop.json")
parent_path = root / "public-tke-terminal-constraint-optimization/result.json"
parent = read(parent_path)
guard_path = root / "public-tke-terminal-constraint-optimization-guard.json"
guard = read(guard_path)
assert guard["status"] == "error" and guard["returncode"] == -15
assert fd["status"] == "stopped_derivative_gate" and tangent["status"] == "passed"
assert fd["point"] == tangent["point"] == parent["gradients"][2]["controls"]
assert fd["direction"] == tangent["direction"]
assert tangent["changed_ordinary_endpoint_fields"] == []
assert all(row["passed"] for row in tangent["checks"])
assert np.isclose(tangent["tangent_derivative"], fd["derivative"], rtol=1e-5, atol=1e-9)
assert len(fd["samples"]) == 8
matches = []
for row in fd["samples"]:
    value = (row["plus"] - row["minus"]) / (2 * row["epsilon"])
    assert value == row["derivative"]
    matched = bool(np.isclose(value, fd["derivative"], rtol=2e-3, atol=1e-8))
    assert matched == row["passed"]
    matches.append(matched)
assert sum(matches) == 1
assert all(row["status"] == "completed" for row in parent["gradients"])
for row in parent["gradients"]:
    assert row["ordinary_endpoint_changed_fields"] == []
    bound(row["physical_initial_cotangent"])

fields = ("temp", "salt", "u", "v", "w", "tke", "eke")
with np.load(bound(tangent["tangent_snapshot"])) as archive:
    products = {name: archive[name] for name in fields}
rows = []
for sample in fd["samples"]:
    epsilon = sample["epsilon"]
    records = {row["sign"]: row for row in fd["snapshots"] if row["epsilon"] == epsilon}
    assert set(records) == {"plus", "minus"}
    with np.load(bound(records["plus"])) as plus, np.load(bound(records["minus"])) as minus:
        assert plus["failure_code"] == minus["failure_code"] == 0
        row = dict(epsilon=epsilon, scalar_match=sample["passed"], fields={})
        for name, product in products.items():
            secant = (plus[name] - minus[name]) / (2 * epsilon)
            error, norm = float(np.linalg.norm(secant - product)), float(np.linalg.norm(product))
            row["fields"][name] = dict(
                tangent_norm=norm,
                relative_error=error / max(norm, float(np.linalg.norm(secant)), 1e-30),
                passed=bool(np.isfinite(secant).all() and error <= 2e-3 * norm + 1e-8),
            )
        row["active_tke_sign_crossings"] = int(np.count_nonzero(
            ((plus["tke"] > 0) != (minus["tke"] > 0)) & plus["maskW"][..., None]
        ))
    rows.append(row)

stopped_directory = root / "public-tke-terminal-constraint-stopped"
assert not stopped_directory.exists()
stopped = copy.deepcopy(parent)
stopped.update(
    status="stopped_derivative_gate", original_producer=parent["producer"],
    producer=reference(Path(__file__)), parent=reference(parent_path),
    terminal_guard=reference(guard_path), stop_event=reference(root / "constraint-numerical-gate-stop.json"),
    derivative_gate=reference(root / "public-tke-constraint-cost-start-last-scale/result.json"),
    tangent_verification=reference(root / "public-tke-constraint-cost-start-tangent/result.json"),
    required_finite_difference_matches=2, measured_matches=1,
    completed_case=False, completed_constrained_optimization=False,
    minimum_certified=False, infeasibility_certified=False,
)
for row in stopped["evaluations"]:
    if row["status"] == "running":
        row["status"] = "interrupted_at_derivative_gate"
write_result(stopped_directory / "result.json", stopped)
write_result(output, dict(
    status="passed", producer=reference(Path(__file__)), evidence=evidence,
    measurements=rows, finite_difference_matches=sum(matches), required_matches=2,
    tangent_derivative=tangent["tangent_derivative"], adjoint_derivative=fd["derivative"],
    stopped_search=reference(stopped_directory / "result.json"),
    new_ocean_steps=0, completed_case=False,
    scope="The saved search is incomplete at an unresolved directional finite-difference gate. "
    "Independent tangent/adjoint agreement and exact native endpoint replay pass. Endpoint field "
    "secants quantify conditioning at the sampled scales; no unique mechanism, minimum, "
    "infeasibility certificate or complete perturbation program is inferred.",
    seconds=time.perf_counter() - started,
))
