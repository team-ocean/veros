"""Resolve selected terminal scales using saved accepted-point tangent products."""

from pathlib import Path
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "public-tke-terminal-accepted-point/result.json"
previous = json.loads(parent.read_text())
assert previous["status"] == "stopped_derivative_gate"
assert previous["measurements"][-1]["step"] == 3600
for name, digest in previous["provenance"]["source_sha256"].items():
    if name.startswith("veros/") or name.startswith("benchmarks/ad_demos/") and not name.endswith("/triage.py"):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
directory = root / "public-tke-terminal-accepted-point-finer"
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
    provenance=collect(config, source_directory=directory / "sources"),
    measurements=[],
    state_snapshots=[],
    selected_epsilons=[1e-8, 3e-9],
    skipped_epsilons=[],
    completed_case=False,
    new_ad_trajectory=False,
    scope="Complete finer signed forcing pairs at the accepted heat point using source-bound retained "
    "terminal and intermediate tangent products. Preserve all earlier samples and stop once terminal "
    "heat has two matching scales at unchanged rtol=2e-3/atol=1e-8. The second pair is conditional. "
    "No new AD trajectory, reverse solve, intermediate scalar gate or optimizer iteration is run.",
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
    samples = list(previous["measurements"][-1]["finite_differences"])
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
        samples.append(row)
        matches = sum(sample["heat_passed"] for sample in samples)
        report.update(terminal_heat_matches=matches, retained_terminal_samples=samples)
        save()
        if matches >= 2:
            report["skipped_epsilons"] = [value for value in report["selected_epsilons"] if value < epsilon]
            report["status"] = "passed"
            break
    else:
        report["status"] = "stopped_derivative_gate"
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
