"""Test one radial extension of the first actual feasibility trial without derivatives."""

from pathlib import Path
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
paths = [
    root / name / "result.json"
    for name in (
        "public-tke-terminal-objective",
        "public-tke-terminal-constraint-first-trial",
    )
]
zero, first = (json.loads(path.read_text()) for path in paths)
assert zero["status"] == "passed" and first["status"] == "measured"
assert first["config"] == zero["config"] and not first["first_trial_feasible"]
assert len(first["evaluations"]) == 1 and all(item["passed"] for item in first["checks"])
for name, digest in first["provenance"]["source_sha256"].items():
    if name.startswith("veros/") or name in (
        "benchmarks/ad_demos/research_ocean.py",
        "benchmarks/ad_demos/responses.py",
        "benchmarks/ad_demos/common.py",
        "benchmarks/ad_demos/finite_response.py",
    ):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
directory = root / "public-tke-terminal-constraint-radial-witness"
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
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research import control_indices
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = zero["config"]
point = 1.05 * np.asarray(first["evaluations"][0]["controls"])
assert np.linalg.norm(point) < 1
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    provenance=collect(config, source_directory=directory / "sources"),
    controls=point.tolist(),
    radial_factor=1.05,
    control_norm=float(np.linalg.norm(point)),
    target_overturning_sv=first["target_overturning_sv"],
    observations=[],
    checks=[],
    completed_case=False,
    new_ad_products=False,
    scope="One predeclared 5% radial extension of the original solver's measured first feasibility "
    "trial. A successful full ordinary trajectory and unchanged physical budgets establish a "
    "feasible control witness within the original radius. This is not an optimizer iteration, "
    "a minimum-cost certificate, or completion of the original constrained program.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


checks = Checks(on_update=save)
report["checks"], report["metrics"] = checks.items, checks.metrics
save()
try:
    case = CASES["perturbation_trajectory"]
    ocean = ResearchOcean(config, case)
    reference = zero["initial_snapshot"]
    assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
    with np.load(reference["path"]) as archive:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )
    response = Response(ocean, control_indices(case), config)
    provider = response.finite_provider()
    provider.activate("forward")
    carry, parameters = provider.controls(jnp.asarray(point), 0, 0)
    for step in range(1, 3601):
        carry, _ = ocean.prepared.step(carry, parameters=parameters)
        ocean.prepared.check_status(carry)
        if step in (1200, 2400, 3600):
            observed = ocean.observe(carry)
            report["observations"].append(
                dict(step=step, heat=float(observed[ocean.heat_index]), amoc=float(observed[ocean.amoc_index]))
            )
        if step % 360 == 0:
            report["forward_step"] = step
            save()
            print(json.dumps(dict(step=step)), flush=True)
    slack = float(report["target_overturning_sv"] - observed[ocean.amoc_index])
    report.update(slack_sv=slack, feasible=slack >= -1e-8, scaled_cost=float(0.5 * point @ point))
    checks.require("nonlinear ten-percent target witness", slack >= -1e-8, dict(slack_sv=slack))
    checks.require("admissible forcing norm", float(np.linalg.norm(point)) <= 1 + 1e-9, point.tolist())
    ocean.check_controls(response.full(jnp.asarray(point)), checks)
    area = float(jnp.sum(ocean.area))
    checks.close(
        "applied heat redistribution budget",
        carry.variables.research_heat_input / (20 * area * 3600 * ocean.dt),
        0,
        atol=1e-8,
    )
    checks.close(
        "applied salinity redistribution budget",
        carry.variables.research_salt_input / (3.5e-6 * area * 3600 * ocean.dt),
        0,
        atol=1e-8,
    )
    path = directory / "ordinary-endpoint.npz"
    arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
    arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
    arrays.update({"parameter_" + name: np.asarray(value) for name, value in parameters.items() if value is not None})
    np.savez_compressed(path, **arrays)
    report.update(
        status="passed" if all(item["passed"] for item in checks.items) else "failed",
        endpoint=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
    )
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
