"""Execute the original heat optimizer's first iteration using its verified gradient."""

from pathlib import Path
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
paths = [
    root / name
    for name in (
        "public-tke-terminal-objective/result.json",
        "public-tke-terminal-scale-audit/result.json",
    "terminal-feature-schedule-source-compatibility.json",
    )
]
previous, scale_audit, compatibility = (json.loads(path.read_text()) for path in paths)
assert previous["status"] == scale_audit["status"] == compatibility["status"] == "passed"
assert all(row["passed"] for row in scale_audit["checks"])
assert hashlib.sha256(paths[0].read_bytes()).hexdigest() == scale_audit["parent"]["sha256"]
for name, digest in compatibility["unchanged_numerical_sources"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
for name, digest in compatibility["current_adapter_source_sha256"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
directory = root / "public-tke-terminal-heat-first-step"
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
from benchmarks.ad_demos.common import Checks, descend
from benchmarks.ad_demos.finite_response import TerminalFeature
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
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    provenance=collect(config, source_directory=directory / "sources"),
    evaluations=[],
    progress=[],
    completed_case=False,
    completed_heat_optimization=False,
    original_heat_iteration_limit=8,
    requested_stage_iterations=1,
    scope="One unchanged descend iteration for the original terminal heat loss and radius-one forcing "
    "domain, after its original derivative scale audit passes. Reuse only the source-bound zero-point "
    "terminal gradient. Retain complete ordinary trial trajectories and memoize identical evaluations. "
    "This is the first of up to eight original heat iterations, not the complete perturbation program.",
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
    reference = previous["initial_snapshot"]
    path = Path(reference["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == reference["sha256"]
    with np.load(path) as archive:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )
    response = Response(ocean, control_indices(case), config)
    provider = response.finite_provider()
    provider.activate("forward")
    baseline = previous["terminal_loss"]["baseline_heat"]
    point = jnp.asarray(previous["control_point"])
    gradient = jnp.asarray(previous["gradient"])
    cache, carries = {tuple(np.asarray(point)): 0.0}, {}
    base_reference = next(ref for ref in previous["state_snapshots"] if ref["label"] == "state-3600-base")
    base_path = Path(base_reference["path"])
    assert hashlib.sha256(base_path.read_bytes()).hexdigest() == base_reference["sha256"]
    with np.load(base_path) as archive:
        assert archive["failure_code"] == 0
        carries[tuple(np.asarray(point))] = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )

    class FirstHeatStep(TerminalFeature):
        def value_and_grad(self, z):
            assert np.array_equal(z, point), "Only the initial gradient is verified for reuse in this stage"
            report["reused_initial_gradient"] = np.asarray(gradient).tolist()
            save()
            return jnp.asarray(0.0), gradient

        def __call__(self, z):
            key = tuple(np.asarray(z))
            if key in cache:
                return jnp.asarray(cache[key])
            row = dict(controls=list(key), status="running", observations=[], snapshots=[])
            report["evaluations"].append(row)
            save()
            carry, parameters = provider.controls(z, 0, 0)
            for step in range(1, 3601):
                carry, _ = ocean.prepared.step(carry, parameters=parameters)
                ocean.prepared.check_status(carry)
                if step % 360 == 0:
                    row["step"] = step
                    save()
                    print(json.dumps(dict(trial=len(report["evaluations"]), step=step)), flush=True)
                if step in (1200, 2400, 3600):
                    observation = ocean.observe(carry)
                    row["observations"].append(
                        dict(
                            step=step,
                            heat=float(observation[ocean.heat_index]),
                            amoc=float(observation[ocean.amoc_index]),
                        )
                    )
                    path = directory / f"trial-{len(report['evaluations'])}-{step}.npz"
                    arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
                    arrays.update(
                        failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration)
                    )
                    arrays.update(
                        {
                            "parameter_" + name: np.asarray(value)
                            for name, value in parameters.items()
                            if value is not None
                        }
                    )
                    np.savez_compressed(path, **arrays)
                    row["snapshots"].append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                    save()
            value = float(-(observation[ocean.heat_index] - baseline))
            cache[key], carries[key] = value, carry
            row.update(status="completed", loss=value)
            save()
            return jnp.asarray(value)

    function = FirstHeatStep(response, ocean.heat_index, scale=-1, offset=baseline)

    def progress(measurement):
        report["progress"].append(measurement)
        save()

    fit, history = descend(function, point, iterations=1, radius=1, on_iteration=progress)
    checks.require("bounded heat redistribution improves", history[-1] < history[0] - 1e-6, history)
    checks.require("admissible forcing norm", float(jnp.linalg.norm(fit)) <= 1 + 1e-9, fit.tolist())
    ocean.check_controls(response.full(fit), checks)
    final = carries[tuple(np.asarray(fit))]
    area = float(jnp.sum(ocean.area))
    checks.close(
        "applied heat redistribution budget",
        final.variables.research_heat_input / (20 * area * 3600 * ocean.dt),
        0,
        atol=1e-8,
    )
    checks.close(
        "applied salinity redistribution budget",
        final.variables.research_salt_input / (3.5e-6 * area * 3600 * ocean.dt),
        0,
        atol=1e-8,
    )
    report.update(
        status="passed" if all(check["passed"] for check in checks.items) else "failed",
        heat_controls=fit.tolist(),
        heat_loss_history=history,
        remaining_heat_iterations=7,
        initial_state_optimization_complete=False,
        constrained_optimization_complete=False,
    )
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
