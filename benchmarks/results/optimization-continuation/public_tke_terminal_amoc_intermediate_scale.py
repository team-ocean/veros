"""Probe overturning Taylor curvature with one complete intermediate forcing pair."""

from pathlib import Path
import hashlib
import json
import math
import os
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "public-tke-terminal-objective/result.json"
previous = json.loads(parent.read_text())
assert previous["status"] == "passed"
assert previous["measurements"][-1]["step"] == 3600
preflight_path = root / "terminal-overturning-scale-preflight.json"
preflight = json.loads(preflight_path.read_text())
compatibility_path = root / "terminal-feature-schedule-source-compatibility.json"
compatibility = json.loads(compatibility_path.read_text())
assert compatibility["status"] == "passed" and not preflight["taylor_passed"]
assert compatibility["parents"][0]["sha256"] == hashlib.sha256(parent.read_bytes()).hexdigest()
for group in ("unchanged_numerical_sources", "current_adapter_source_sha256"):
    for name, digest in compatibility[group].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
directory = root / "public-tke-terminal-amoc-intermediate-scale"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
os.environ.update(
    JAX_PLATFORMS="cuda,cpu",
    XLA_PYTHON_CLIENT_PREALLOCATE="false",
    JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu",
)
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research import control_indices
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = previous["config"]
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    scalar_preflight_parent=dict(
        path=str(preflight_path), sha256=hashlib.sha256(preflight_path.read_bytes()).hexdigest()
    ),
    compatibility_parent=dict(
        path=str(compatibility_path), sha256=hashlib.sha256(compatibility_path.read_bytes()).hexdigest()
    ),
    provenance=collect(config, source_directory=directory / "sources"),
    measurements=[],
    state_snapshots=[],
    selected_epsilons=[1.5e-7],
    skipped_epsilons=[],
    completed_case=False,
    new_ad_trajectory=False,
    scope="One complete signed forcing pair at the original zero point, epsilon=1.5e-7, selected below "
    "the measured local stock-ice crossing radius to sample overturning Taylor curvature above scalar "
    "roundoff. That local margin does not certify the whole trajectory. Retain all nine original and "
    "two previous fine scales. Evaluate unchanged scalar plateau/Taylor criteria with the independent "
    "streamed tangent. This directional screen supplies no full control gradient or new AD trajectory.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def snapshot(step, label, carry, parameters):
    path = directory / f"state-{step}-{label}.npz"
    assert not path.exists()
    arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
    arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
    arrays.update({"parameter_" + name: np.asarray(value) for name, value in parameters.items() if value is not None})
    np.savez_compressed(path, **arrays)
    report["state_snapshots"].append(
        dict(step=step, case=label, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    )
    save()


save()
try:
    case = CASES["perturbation_trajectory"]
    ocean = ResearchOcean(config, case)
    reference = previous["initial_snapshot"]
    path = Path(reference["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == reference["sha256"]
    with np.load(path) as archive:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )
    provider = Response(ocean, control_indices(case), config).finite_provider()
    provider.activate("forward")
    point, direction = jnp.asarray(previous["control_point"]), jnp.asarray(previous["direction"])
    report.update(control_point=previous["control_point"], direction=previous["direction"])
    for epsilon in report["selected_epsilons"]:
        plus, pp = provider.controls(point + epsilon * direction, 0, 0)
        minus, pm = provider.controls(point - epsilon * direction, 0, 0)
        for step in range(1, 3601):
            plus, _ = ocean.prepared.step(plus, parameters=pp)
            minus, _ = ocean.prepared.step(minus, parameters=pm)
            codes = np.asarray(jnp.stack((plus.failure_code, minus.failure_code)))
            if np.any(codes):
                snapshot(step, f"plus-{epsilon}", plus, pp)
                snapshot(step, f"minus-{epsilon}", minus, pm)
                ocean.prepared.check_status(plus)
                ocean.prepared.check_status(minus)
            if step % 360 == 0:
                report.update(active_epsilon=epsilon, forward_step=step)
                save()
                print(json.dumps(dict(epsilon=epsilon, step=step)), flush=True)
            if step not in (1200, 2400, 3600):
                continue
            old = next(row for row in previous["measurements"] if row["step"] == step)
            pv, mv = ocean.observe(plus), ocean.observe(minus)
            row = dict(step=step, epsilon=epsilon)
            for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
                derivative = float((pv[index] - mv[index]) / (2 * epsilon))
                row.update(
                    {
                        name: derivative,
                        name + "_plus": float(pv[index]),
                        name + "_minus": float(mv[index]),
                        name + "_passed": bool(np.isclose(derivative, old[name + "_jvp"], rtol=2e-3, atol=1e-8)),
                    }
                )
            report["measurements"].append(row)
            snapshot(step, f"plus-{epsilon}", plus, pp)
            snapshot(step, f"minus-{epsilon}", minus, pm)
    samples = preflight["samples"][:9] + [row] + preflight["samples"][9:]
    baseline = previous["measurements"][-1]["amoc_value"]
    derivative = -previous["measurements"][-1]["amoc_jvp"]
    for sample in samples:
        epsilon = sample["epsilon"]
        fd = -(sample["amoc_plus"] - sample["amoc_minus"]) / (2 * epsilon)
        remainder = abs(-(sample["amoc_plus"] - baseline) - epsilon * derivative)
        sample.update(
            central_difference=fd, remainder=remainder, matched=abs(fd - derivative) <= 1e-8 + 2e-3 * abs(derivative)
        )
    orders = [
        (
            math.log(a["remainder"] / b["remainder"]) / math.log(a["epsilon"] / b["epsilon"])
            if min(a["remainder"], b["remainder"]) > 1e-13
            else None
        )
        for a, b in zip(samples, samples[1:])
    ]
    matches = sum(sample["matched"] for sample in samples)
    taylor = any(order is not None and 1.7 < order < 2.3 for order in orders) or max(
        sample["remainder"] for sample in samples
    ) <= 1e-9 * max(1, abs(preflight["constraint_value"]))
    report.update(
        status="measured",
        finite_difference_matches=matches,
        taylor_passed=taylor,
        scalar_gate_passed=matches >= 2 and taylor,
        taylor_orders=orders,
        samples=samples,
        full_control_gradient_verified=False,
    )
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
