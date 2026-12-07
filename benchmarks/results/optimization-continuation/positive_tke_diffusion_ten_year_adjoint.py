"""Verify the complete native checkpoint adjoint after the ten-year scalar gates."""

from pathlib import Path
import hashlib
import json
import os
import sys
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "positive-tke-diffusion-long-completion/result.json"
trajectory = json.loads(parent.read_text())
assert trajectory["status"] == "completed"
assert trajectory["measurements"][-1]["step"] == 3600
assert all(min(row["matches"].values()) >= 2 for row in trajectory["measurements"])
initial_parent = Path(trajectory["initial_parent"]["path"])
assert hashlib.sha256(initial_parent.read_bytes()).hexdigest() == trajectory["initial_parent"]["sha256"]
annual = json.loads(initial_parent.read_text())
physics = Path(annual["physics_parent"]["path"]).parent / "physics"
for name, digest in trajectory["provenance"]["source_sha256"].items():
    if name.startswith("veros/"):
        assert hashlib.sha256((physics / name).read_bytes()).hexdigest() == digest, name
reports = [trajectory]
while reports[-1].get("parent"):
    reference = reports[-1]["parent"]
    path = Path(reference["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == reference["sha256"]
    report = json.loads(path.read_text())
    reports.append(report)
    if path == initial_parent:
        break
ad_rows = {row["step"]: row for report in reversed(reports) for row in report.get("measurements", [])}
assert all(step in ad_rows for step in (1200, 2400, 3600))
directory = root / "positive-tke-diffusion-ten-year-adjoint"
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
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = dict(trajectory["config"], steps=3600, spinup_steps=0)
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"),
    checks=[],
    observation_records=[],
    adopted=False,
    completed_case=False,
    scope="Native public finite-response checkpoint VJP of the mean heat observation at response days "
    "1200/2400/3600 in the frozen experimental model. Compare the complete control gradient contraction "
    "with the independently retained tangent trajectory and two complete forcing pairs. This is "
    "checkpoint/derivative verification, not optimization or physical adoption.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def check(name, passed, **detail):
    report["checks"].append(dict(name=name, passed=bool(passed), detail=detail))
    save()
    assert passed, (name, detail)


save()
try:
    changes = {
        name
        for name in set(report["provenance"]["source_sha256"]) | set(trajectory["provenance"]["source_sha256"])
        if report["provenance"]["source_sha256"].get(name) != trajectory["provenance"]["source_sha256"].get(name)
    }
    check("numerical sources unchanged", changes <= {"benchmarks/ad_demos/triage.py"}, changed=sorted(changes))
    pair_parent = trajectory["finer_parent"]
    pair_path = Path(pair_parent["path"])
    assert hashlib.sha256(pair_path.read_bytes()).hexdigest() == pair_parent["sha256"]
    intermediate = json.loads(pair_path.read_text())
    fd_by_step = {}
    for prior in reversed(reports):
        for row in prior.get("measurements", []):
            for sample in row.get("finite_differences", []):
                fd_by_step[row["step"], sample["epsilon"]] = sample
    for sample in intermediate["intermediate_scalar_checks"]:
        fd_by_step[sample["step"], sample["epsilon"]] = sample
    tangent = float(np.mean([ad_rows[step]["heat_jvp"] for step in (1200, 2400, 3600)]))
    report["mean_heat_products"] = dict(jvp=tangent, finite_differences=[])
    for epsilon in (3e-8, 1e-7):
        fd = float(np.mean([fd_by_step[step, epsilon]["heat"] for step in (1200, 2400, 3600)]))
        report["mean_heat_products"]["finite_differences"].append(dict(epsilon=epsilon, value=fd))
        check(
            "mean heat finite difference",
            np.isclose(fd, tangent, rtol=2e-3, atol=1e-8),
            epsilon=epsilon,
            finite_difference=fd,
            tangent=tangent,
        )
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    initial = annual["native_prepared_initial_snapshot"]
    path = Path(initial["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == initial["sha256"]
    with np.load(path) as archive:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )
    check("settings unchanged", dict(ocean.sim.state.settings.items()) == trajectory["response_settings"])
    provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
    original_observe = provider.observe
    start_time = float(ocean.initial.variables.time)

    def observe(carry):
        value = original_observe(carry)
        if not isinstance(value, jax.core.Tracer):
            day = round((float(carry.variables.time) - start_time) / ocean.dt)
            if day in (1200, 2400, 3600):
                report["observation_records"].append(
                    dict(step=day, heat=float(value[ocean.heat_index]), amoc=float(value[ocean.amoc_index]))
                )
                save()
        return value

    provider.observe = observe
    zero = jnp.zeros(4, dtype=jnp.float64)
    direction = jnp.arange(1, 5, dtype=jnp.float64)
    direction /= jnp.linalg.norm(direction)
    n_observations = ocean.observe(ocean.initial).size
    seed = jnp.zeros((3, n_observations)).at[:, ocean.heat_index].set(1 / 3)
    original_gradient = provider.driver.value_and_grad

    def checkpoint_gradient(*args, **kwargs):
        report["phase"] = "checkpoint_reverse_segment"
        report["active_segment_steps"] = kwargs["n_steps"]
        report["active_segment_start_time"] = float(args[0].variables.time)
        save()
        result = original_gradient(*args, **kwargs)
        report.setdefault("completed_segments", []).append(result.statistics)
        save()
        return result

    provider.driver.value_and_grad = checkpoint_gradient
    report["phase"] = "native_checkpoint_vjp"
    save()
    gradient = provider.vjp(zero, seed)
    jax.block_until_ready(gradient)
    report["checkpoint_statistics"] = provider.statistics
    report["gradient"] = np.asarray(gradient).tolist()
    contraction = float(jnp.vdot(gradient, direction))
    tangent = float(np.mean([ad_rows[step]["heat_jvp"] for step in (1200, 2400, 3600)]))
    report["adjoint_contraction"] = contraction
    report["streamed_tangent"] = tangent
    check("finite gradient", np.isfinite(gradient).all())
    check(
        "ten-year forward reverse derivative",
        np.isclose(contraction, tangent, rtol=1e-5, atol=1e-9),
        adjoint=contraction,
        tangent=tangent,
    )
    for row in report["observation_records"]:
        for name in ("heat", "amoc"):
            check(
                "native canonical observation",
                np.isclose(row[name], ad_rows[row["step"]][name + "_value"], rtol=1e-13, atol=1e-13),
                step=row["step"],
                observation=name,
                actual=row[name],
                expected=ad_rows[row["step"]][name + "_value"],
            )
    for step in (1200, 2400, 3600):
        check(
            "observation boundary recorded",
            any(row["step"] == step for row in report["observation_records"]),
            step=step,
        )
    check("three checkpoint segments", len(provider.statistics) == 3)
    for statistics in provider.statistics:
        check(
            "checkpoint replay",
            statistics["checkpoint_observation_discrepancy"] == 0,
            step=statistics["observation_boundary"],
            discrepancy=statistics["checkpoint_observation_discrepancy"],
        )
    report.update(status="passed", phase="complete")
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
