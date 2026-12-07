"""Bound the finite-update range without repeating the verified gradient."""

from pathlib import Path
import ast
import hashlib
import json
import os
import sys
import time
import traceback
import zipfile

root = Path(__file__).resolve().parent
parent = root / "positive-tke-diffusion-ten-year-adjoint/result.json"
adjoint = json.loads(parent.read_text())
assert adjoint["status"] == "passed" and all(row["passed"] for row in adjoint["checks"])
long_path = Path(adjoint["parent"]["path"])
assert hashlib.sha256(long_path.read_bytes()).hexdigest() == adjoint["parent"]["sha256"]
trajectory = json.loads(long_path.read_text())
initial_path = Path(trajectory["initial_parent"]["path"])
assert hashlib.sha256(initial_path.read_bytes()).hexdigest() == trajectory["initial_parent"]["sha256"]
annual = json.loads(initial_path.read_text())
physics = Path(annual["physics_parent"]["path"]).parent / "physics"
for name, digest in adjoint["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
directory = root / "positive-tke-diffusion-finite-update-range"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
sys.path.insert(0, str(physics))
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
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = dict(adjoint["config"])
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"),
    measurements=[],
    state_snapshots=[],
    adopted=False,
    completed_case=False,
    new_ad_trajectories=0,
    scope="Test 1e-5 and, only if needed, 1e-7 finite updates along the verified normalized mean-heat "
    "gradient after the native 1e-3 prediction fails. Preserve the original 0.5% plus 1e-8 tolerance "
    "and stop this bounded probe after the first passing update. No gradient or optimization repeats.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    with zipfile.ZipFile(adjoint["provenance"]["source_snapshot"]) as archive:
        old = {name: archive.read(name).decode() for name in archive.namelist() if name.startswith("benchmarks/")}
    changes = {
        name
        for name in set(adjoint["provenance"]["source_sha256"]) | set(report["provenance"]["source_sha256"])
        if adjoint["provenance"]["source_sha256"].get(name) != report["provenance"]["source_sha256"].get(name)
    }
    assert changes <= {
        "benchmarks/ad_demos/common.py",
        "benchmarks/ad_demos/responses.py",
        "benchmarks/ad_demos/triage.py",
    }, changes
    for name, removed in (
        ("benchmarks/ad_demos/common.py", "gradient_checks"),
        ("benchmarks/ad_demos/responses.py", "audit"),
    ):

        def retained(source):
            tree = ast.parse(source)
            if removed == "audit":
                for node in tree.body:
                    if isinstance(node, ast.ClassDef) and node.name == "Response":
                        node.body = [
                            item for item in node.body if not isinstance(item, ast.FunctionDef) or item.name != removed
                        ]
            else:
                tree.body = [
                    item for item in tree.body if not isinstance(item, ast.FunctionDef) or item.name != removed
                ]
            return ast.dump(tree)

        assert retained(old[name]) == retained(Path(name).read_text()), name
    report["source_changes"] = sorted(changes)
    report["source_compatibility"] = (
        "All forward physics, controls and response methods match; only the unused gradient audit and evidence index differ."
    )
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    assert dict(ocean.sim.state.settings.items()) == trajectory["response_settings"]
    initial = annual["native_prepared_initial_snapshot"]
    path = Path(initial["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == initial["sha256"]
    with np.load(path) as archive:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )
    provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
    provider.activate("forward")
    gradient = np.asarray(adjoint["gradient"])
    norm = float(np.linalg.norm(gradient))
    direction = jnp.asarray(gradient / norm)
    observations = {row["step"]: row for row in adjoint["observation_records"]}
    baseline = float(np.mean([observations[step]["heat"] for step in (1200, 2400, 3600)]))
    report.update(direction=np.asarray(direction).tolist(), gradient_norm=norm, baseline_mean_heat=baseline)
    save()
    original_path = root / "positive-tke-diffusion-finite-updates/result.json"
    original = json.loads(original_path.read_text())
    assert original["status"] == "measured" and not original["measurements"][0]["prediction_passed"]
    assert original["parent"] == report["parent"]
    report["original_finite_update"] = dict(
        path=str(original_path), sha256=hashlib.sha256(original_path.read_bytes()).hexdigest()
    )
    report["requested_epsilons"] = [1e-5, 1e-7]
    for epsilon in (1e-5, 1e-7):
        point = epsilon * direction
        carry, parameters = provider.controls(point, 0, 0)
        checks = Checks()
        ocean.check_controls(provider.response.full(point), checks)
        row = dict(epsilon=epsilon, observations=[], checks=checks.items)
        report["measurements"].append(row)
        save()
        for step in range(1, 3601):
            carry, _ = ocean.prepared.step(carry, parameters=parameters)
            if int(carry.failure_code):
                report.update(native_failure_step=step, native_failure_epsilon=epsilon)
                save()
                ocean.prepared.check_status(carry)
            if step in (1200, 2400, 3600):
                value = ocean.observe(carry)
                row["observations"].append(
                    dict(step=step, heat=float(value[ocean.heat_index]), amoc=float(value[ocean.amoc_index]))
                )
                save()
                print(json.dumps(dict(epsilon=epsilon, step=step, heat=row["observations"][-1]["heat"])), flush=True)
        mean = float(np.mean([item["heat"] for item in row["observations"]]))
        actual, predicted = mean - baseline, epsilon * norm
        row.update(
            mean_heat=mean,
            actual_change=actual,
            predicted_change=predicted,
            prediction_error=abs(actual - predicted),
            improves=bool(actual > 1e-6),
        )
        if epsilon > 0:
            row["prediction_tolerance"] = 1e-8 + 5e-3 * abs(predicted)
            row["prediction_passed"] = bool(abs(actual - predicted) <= row["prediction_tolerance"])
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
        path = directory / f"state-3600-{epsilon}.npz"
        arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
        arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
        arrays.update(
            {"parameter_" + name: np.asarray(value) for name, value in parameters.items() if value is not None}
        )
        np.savez_compressed(path, **arrays)
        report["state_snapshots"].append(
            dict(epsilon=epsilon, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        )
        save()
        if row["prediction_passed"]:
            report["stopped_after_passing_update"] = epsilon
            break
    report["status"] = "measured"
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
