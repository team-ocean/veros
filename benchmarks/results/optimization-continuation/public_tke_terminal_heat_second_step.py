"""Continue the original heat optimizer with its verified accepted-point gradient."""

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
additional_paths = [
    root / name / "result.json"
    for name in (
        "public-tke-terminal-heat-first-step",
        "public-tke-terminal-accepted-point",
        "public-tke-terminal-accepted-point-adjoint",
    )
]
first, warm, adjoint = (json.loads(path.read_text()) for path in additional_paths)
assert first["status"] == adjoint["status"] == "passed" and adjoint["cotangent_reuse_verified"]
assert first["heat_controls"] == adjoint["control_point"] == warm["control_point"]
assert first["heat_loss_history"][-1] == adjoint["value"]
assert first["config"] == warm["config"] == adjoint["config"] == previous["config"]
assert adjoint["parents"][0]["sha256"] == hashlib.sha256(additional_paths[1].read_bytes()).hexdigest()
for name, digest in adjoint["provenance"]["source_sha256"].items():
    if name.startswith("veros/") or name.startswith("benchmarks/ad_demos/") and not name.endswith("/triage.py"):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
for name, digest in compatibility["unchanged_numerical_sources"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
for name, digest in compatibility["current_adapter_source_sha256"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
directory = root / "public-tke-terminal-heat-second-step"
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
    parents=[
        dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths + additional_paths
    ],
    provenance=collect(config, source_directory=directory / "sources"),
    evaluations=[],
    progress=[],
    completed_case=False,
    completed_heat_optimization=False,
    original_heat_iteration_limit=8,
    requested_stage_iterations=1,
    completed_prior_heat_iterations=1,
    scope="One further unchanged descend iteration for the original terminal heat loss and radius-one "
    "forcing domain. Reuse the source-bound accepted-point gradient after selected finite-difference "
    "and public-adjoint checks pass. Retain complete ordinary trials and memoize identical evaluations. "
    "Stitch the original history without duplicating its boundary. This is a staged continuation, not "
    "the complete perturbation program or a new derivative/adjoint experiment.",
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
    point = jnp.asarray(adjoint["control_point"])
    gradient = jnp.asarray(adjoint["gradient"])
    cache, carries = {tuple(np.asarray(point)): adjoint["value"]}, {}
    base_reference = next(ref for ref in warm["state_snapshots"] if ref["label"] == "state-3600-base")
    base_path = Path(base_reference["path"])
    assert hashlib.sha256(base_path.read_bytes()).hexdigest() == base_reference["sha256"]
    with np.load(base_path) as archive:
        assert archive["failure_code"] == 0
        carries[tuple(np.asarray(point))] = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )

    class SecondHeatStep(TerminalFeature):
        def value_and_grad(self, z):
            assert np.array_equal(z, point), "Only the stage's starting gradient is verified for reuse"
            report["reused_starting_gradient"] = np.asarray(gradient).tolist()
            save()
            return jnp.asarray(adjoint["value"]), gradient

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

    function = SecondHeatStep(response, ocean.heat_index, scale=-1, offset=baseline)

    def progress(measurement):
        report["progress"].append(dict(measurement, global_iteration=1 + measurement["iteration"]))
        save()

    fit, history = descend(function, point, iterations=1, radius=1, on_iteration=progress)
    full_history = first["heat_loss_history"][:-1] + history
    checks.require("bounded heat redistribution improves", full_history[-1] < full_history[0] - 1e-6, full_history)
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
    accepted = any(row["stage"] == "accepted" for row in report["progress"])
    stopped = report["progress"][-1]["stopping"] == "backtracking_exhausted"
    if stopped:
        projected = fit - gradient
        projected *= jnp.minimum(1.0, 1 / jnp.maximum(jnp.linalg.norm(projected), 1e-30))
        report["heat_optimizer"] = dict(
            method="normalized gradient descent with finite backtracking",
            stopping="backtracking_exhausted",
            max_iterations=8,
            accepted_iterations=1,
            accepted_steps=[1.0],
            gradient_norm=float(jnp.linalg.norm(gradient)),
            projected_gradient_norm=float(jnp.linalg.norm(fit - projected)),
            gradient_tolerance=1e-12,
            radius=1,
            control_norm=float(jnp.linalg.norm(fit)),
        )
    report.update(
        status="passed" if all(check["passed"] for check in checks.items) else "failed",
        heat_controls=fit.tolist(),
        heat_loss_history=full_history,
        stage_loss_history=history,
        accepted_stage_step=accepted,
        completed_heat_optimization=stopped,
        remaining_heat_iterations=0 if stopped else 6,
        initial_state_optimization_complete=False,
        constrained_optimization_complete=False,
    )
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
