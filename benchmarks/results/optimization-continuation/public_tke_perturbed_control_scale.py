"""Test one less cancellation-sensitive forcing pair at the saved control point."""

from pathlib import Path
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "public-tke-perturbed-control-probe/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "stopped_derivative_gate" and prior["stop_day"] == 240
initial_ref = prior["initial_snapshot"]
directory = root / "public-tke-perturbed-control-scale"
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
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = dict(prior["config"], steps=240)
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"),
    measurements=[],
    snapshots=[],
    new_ad_trajectories=0,
    completed_case=False,
    scope="One coarser 3e-7 complete forcing pair through day 240 at the unit-norm control point. Both prior full-field comparisons agree but the 3e-8 overturning secant misses its small directional derivative. Reuse the saved tangent and unchanged scalar tolerances; no new preparation or AD trajectory.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    for name, digest in prior["provenance"]["source_sha256"].items():
        assert report["provenance"]["source_sha256"][name] == digest, name
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    assert dict(ocean.sim.state.settings.items()) == prior["response_settings"]
    path = Path(initial_ref["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == initial_ref["sha256"]
    with np.load(path) as archive:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )
    provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
    provider.activate("forward")
    point = jnp.asarray(prior["control_point"])
    direction = jnp.asarray(prior["direction"])
    epsilon = 3e-7
    plus, pp = provider.controls(point + epsilon * direction, 0, 0)
    minus, pm = provider.controls(point - epsilon * direction, 0, 0)
    for step in range(1, 241):
        plus, _ = ocean.prepared.step(plus, parameters=pp)
        minus, _ = ocean.prepared.step(minus, parameters=pm)
        ocean.prepared.check_status(plus)
        ocean.prepared.check_status(minus)
        if step % 120:
            continue
        pv, mv = ocean.observe(plus), ocean.observe(minus)
        fd = (pv - mv) / (2 * epsilon)
        target = next(row for row in prior["measurements"] if row["step"] == step)
        row = dict(step=step, epsilon=epsilon)
        for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
            row[name] = float(fd[index])
            row[name + "_plus"] = float(pv[index])
            row[name + "_minus"] = float(mv[index])
            row[name + "_ad"] = target[name + "_jvp"]
            row[name + "_passed"] = bool(np.isclose(fd[index], target[name + "_jvp"], rtol=2e-3, atol=1e-8))
        report["measurements"].append(row)
        save()
    for label, carry, parameters in (("plus", plus, pp), ("minus", minus, pm)):
        path = directory / f"state-240-{label}.npz"
        arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
        arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
        arrays.update(
            {"parameter_" + name: np.asarray(value) for name, value in parameters.items() if value is not None}
        )
        np.savez_compressed(path, **arrays)
        report["snapshots"].append(
            dict(case=label, epsilon=epsilon, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        )
    report["status"] = "measured"
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
