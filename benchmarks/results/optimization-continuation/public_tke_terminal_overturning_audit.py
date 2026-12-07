"""Verify the original overturning gradient and reuse all measured scalar probes."""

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
        "public-tke-terminal-amoc-intermediate-scale/result.json",
        "terminal-feature-schedule-source-compatibility.json",
    )
]
previous, heat_audit, probe, compatibility = (json.loads(path.read_text()) for path in paths)
assert previous["status"] == heat_audit["status"] == compatibility["status"] == "passed"
assert probe["status"] == "measured" and probe["scalar_gate_passed"]
assert compatibility["parents"][0]["sha256"] == hashlib.sha256(paths[0].read_bytes()).hexdigest()
for group in ("unchanged_numerical_sources", "current_adapter_source_sha256"):
    for name, digest in compatibility[group].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
directory = root / "public-tke-terminal-overturning-audit"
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
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.common import Checks, gradient_checks
from benchmarks.ad_demos.finite_response import TerminalFeature, ObservationFunction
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
    control_point=previous["control_point"],
    direction=previous["direction"],
    checks=[],
    phase="terminal_checkpoint_adjoint",
    completed_case=False,
    scope="Actual public terminal overturning-constraint checkpoint gradient at the original zero point. "
    "After replay and independent tangent checks, execute the original common.gradient_checks using "
    "all retained default/fine forcing curves and the intermediate pair. No derivative scale is "
    "omitted and no forward/tangent curve is repeated. Save physical cotangents for the same objective "
    "and point. This completes the constraint's numerical audit, not constrained optimization.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def check(name, passed, *, required=True, **detail):
    key = "checks" if required else "supporting_checks"
    report.setdefault(key, []).append(dict(name=name, passed=bool(passed), detail=detail))
    save()
    if required:
        assert passed, (name, detail)


save()
try:
    case = CASES["perturbation_trajectory"]
    indices = control_indices(case)
    ocean = ResearchOcean(config, case)
    reference = previous["initial_snapshot"]
    path = Path(reference["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == reference["sha256"]
    with np.load(path) as archive:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )
    response = Response(ocean, indices, config)
    provider = response.finite_provider()
    point, direction = jnp.asarray(previous["control_point"]), jnp.asarray(previous["direction"])
    amoc = previous["measurements"][-1]["amoc_value"]
    target = 0.9 * amoc
    loss = target - amoc
    tangent = -previous["measurements"][-1]["amoc_jvp"]
    report.update(target_overturning_sv=target, baseline_overturning_sv=amoc)
    feature = response.terminal_feature(ocean.amoc_index, scale=-1, offset=target)
    assert isinstance(feature, TerminalFeature)
    initial, parameters = provider.controls(point, 0, 0)
    state_bytes = sum(leaf.size * leaf.dtype.itemsize for leaf in jax.tree.leaves(initial))

    def observer(index, carry):
        step = index + 1
        if step % 360 == 0 or step in (1200, 2400):
            report["forward_step"] = step
            if step in (1200, 2400, 3600):
                observation = ocean.observe(carry)
                report.setdefault("observations", []).append(
                    dict(
                        step=step, heat=float(observation[ocean.heat_index]), amoc=float(observation[ocean.amoc_index])
                    )
                )
            save()
            print(json.dumps(dict(phase=report["phase"], step=step)), flush=True)

    original = feature.driver.value_and_grad
    captured = {}

    def retain(*args, **kwargs):
        kwargs.update(observer=observer, max_checkpoint_ram_bytes=84 * state_bytes)
        result = original(*args, **kwargs)
        captured["result"] = result
        path = directory / "physical-initial-cotangent.npz"
        arrays = {
            name: np.asarray(value)
            for name, value in result.gradient.variables.items()
            if value.dtype != jax.dtypes.float0
        }
        arrays.update({"parameter_" + name: np.asarray(value) for name, value in result.parameter_gradient.items()})
        np.savez_compressed(path, **arrays)
        report["physical_initial_cotangent"] = dict(
            path=str(path),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            float0_variables=[
                name for name, value in result.gradient.variables.items() if value.dtype == jax.dtypes.float0
            ],
        )
        _, pullback = jax.vjp(ocean.controls, response.full(point))
        complete = pullback((result.gradient, result.parameter_gradient))[0]
        report["full_control_gradient"] = np.asarray(complete).tolist()
        save()
        return result

    feature.driver.value_and_grad = retain
    value, gradient = feature.value_and_grad(point)
    result = captured["result"]
    contraction = float(jnp.vdot(gradient, direction))
    report.update(
        value=float(value),
        gradient=np.asarray(gradient).tolist(),
        adjoint_contraction=contraction,
        streamed_tangent=tangent,
        checkpoint_statistics=result.statistics,
    )
    check("finite terminal gradient", np.isfinite(gradient).all())
    check("full control pullback finite", np.isfinite(report["full_control_gradient"]).all(), required=False)
    check(
        "full control pullback agrees on forcing controls",
        np.allclose(np.asarray(report["full_control_gradient"])[list(indices)], gradient, rtol=1e-10, atol=1e-10),
    )
    check(
        "terminal objective canonical primal",
        np.isclose(float(value), loss, rtol=1e-12, atol=1e-10),
        actual=float(value),
        expected=loss,
    )
    check(
        "terminal forward reverse derivative",
        np.isclose(contraction, tangent, rtol=1e-5, atol=1e-9),
        adjoint=contraction,
        tangent=tangent,
    )
    expected = next(ref for ref in previous["state_snapshots"] if ref["label"] == "state-3600-base")
    path = Path(expected["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"]
    with np.load(path) as archive:
        changed = [
            name
            for name, actual in result.final.variables.items()
            if not np.array_equal(np.asarray(actual), archive[name])
        ]
    check("terminal canonical replay every field", not changed, changed=changed)
    with np.load(report["physical_initial_cotangent"]["path"]) as archive:
        nonfinite = [name for name in archive.files if not np.isfinite(archive[name]).all()]
    check("saved physical cotangents finite", not nonfinite, required=False, nonfinite=nonfinite)
    audit_checks = Checks(on_update=save)
    report["original_audit_checks"], report["metrics"] = audit_checks.items, audit_checks.metrics

    def key(z):
        return tuple(np.asarray(z).tolist())

    observations = {key(point): float(value)}
    for sample in probe["samples"]:
        observations[key(point + sample["epsilon"] * direction)] = target - sample["amoc_plus"]
        observations[key(point - sample["epsilon"] * direction)] = target - sample["amoc_minus"]

    class RetainedConstraint(ObservationFunction):
        gradient_method = "source-bound public terminal checkpoint adjoint"

        def __init__(self):
            pass

        def __call__(self, z):
            return jnp.asarray(observations[key(z)])

        def value_and_grad(self, z):
            assert key(z) == key(point)
            return value, gradient

        def jvp(self, z, dz):
            assert key(z) == key(point) and key(dz) == key(direction)
            return jnp.asarray(loss), jnp.asarray(tangent)

    gradient_checks(RetainedConstraint(), point, audit_checks, direction=direction, finer_scales=(1.5e-7, 1e-7, 3e-8))
    if float(jnp.linalg.norm(gradient)) > 0:
        candidate = -loss * gradient / jnp.vdot(gradient, gradient)
        report["linearized_feasibility_candidate"] = dict(
            controls=np.asarray(candidate).tolist(),
            norm=float(jnp.linalg.norm(candidate)),
            scope="Local linear model only; no nonlinear feasibility conclusion.",
        )
    report.update(
        status="passed" if all(row["passed"] for row in audit_checks.items) else "failed",
        phase="complete",
        cotangent_reuse_verified=all(row["passed"] for row in report["supporting_checks"]),
    )
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
