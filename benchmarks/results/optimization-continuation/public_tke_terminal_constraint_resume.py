"""Finish the original constrained solver from its exactly replayed cached prefix."""

from pathlib import Path
import hashlib
import ast
import zipfile
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
first_trial_only = globals().get("first_trial_only", False)
paths = [
    root / name / "result.json"
    for name in (
        "public-tke-terminal-objective",
        "public-tke-terminal-overturning-audit",
        "constraint-value-gradient-verified",
    )
]
zero, audit, optimizer_proof = (json.loads(path.read_text()) for path in paths)
assert all(item["status"] == "passed" for item in (zero, audit, optimizer_proof))
assert all(item["passed"] for item in audit["checks"] + audit["original_audit_checks"])
assert audit["config"] == zero["config"] and audit["control_point"] == [0.0] * 4
assert audit["cotangent_reuse_verified"] and optimizer_proof["only_constrained_minimum_changed"]
for name, digest in audit["provenance"]["source_sha256"].items():
    if (
        (name.startswith("veros/") and name != "veros/adjustment.py")
        or name.startswith("benchmarks/ad_demos/")
        and not name.endswith(("/triage.py", "/inverse.py"))
    ):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
assert (
    hashlib.sha256(Path("benchmarks/ad_demos/inverse.py").read_bytes()).hexdigest()
    == optimizer_proof["provenance"]["source_sha256"]["benchmarks/ad_demos/inverse.py"]
)
with zipfile.ZipFile(audit["provenance"]["source_snapshot"]) as archive:
    previous_adjustment = ast.parse(archive.read("veros/adjustment.py"))
current_adjustment = ast.parse(Path("veros/adjustment.py").read_text())
for module in (previous_adjustment, current_adjustment):
    cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "ImplicitResponse")
    cls.body = [node for node in cls.body if not isinstance(node, ast.FunctionDef) or node.name != "stability"]
assert ast.dump(previous_adjustment, include_attributes=False) == ast.dump(current_adjustment, include_attributes=False)
resume_path = root / "public-tke-terminal-constraint-stopped/result.json"
replay_path = root / "constraint-prefix-replay.json"
resume, replay = [json.loads(path.read_text()) for path in (resume_path, replay_path)]
assert resume["status"] == "stopped_derivative_gate" and replay["status"] == "passed"
raw_parent_path = Path(resume["parent"]["path"])
assert hashlib.sha256(raw_parent_path.read_bytes()).hexdigest() == resume["parent"]["sha256"]
raw_parent = json.loads(raw_parent_path.read_text())
assert replay["parents"][-1]["sha256"] == resume["parent"]["sha256"]
assert resume["config"] == zero["config"]
assert hashlib.sha256(Path("benchmarks/ad_demos/inverse.py").read_bytes()).hexdigest() == replay["inverse_source_sha256"]
directory = root / (
    "public-tke-terminal-constraint-first-trial" if first_trial_only else "public-tke-terminal-constraint-resume"
)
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
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.finite_response import TerminalFeature
from benchmarks.ad_demos.inverse import constrained_minimum
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research import control_indices
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = zero["config"]
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    entrypoint=dict(
        path=str(Path(globals().get("entrypoint", __file__)).resolve()),
        sha256=hashlib.sha256(Path(globals().get("entrypoint", __file__)).read_bytes()).hexdigest(),
    ),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    provenance=collect(config, source_directory=directory / "sources"),
    evaluations=[],
    gradients=[],
    progress=[],
    checks=[],
    completed_case=False,
    completed_constrained_optimization=False,
    first_trial_only=first_trial_only,
    resume_parent=dict(path=str(resume_path), sha256=hashlib.sha256(resume_path.read_bytes()).hexdigest()),
    replay_verification=dict(path=str(replay_path), sha256=hashlib.sha256(replay_path.read_bytes()).hexdigest()),
    conditioning_limitation=resume["derivative_gate"],
    original_prefix_replayed=False,
    phase="constraint_optimization",
    scope="Original radius-one SLSQP feasibility restoration and minimum-cost problem, unchanged starts, "
    "iteration limits, tolerances, target and KKT checks. Reuse only the verified zero-point "
    "constraint gradient. Memoize identical ordinary trials and actual public terminal adjoints; "
    "save every necessary physical pullback and ordinary endpoint. This is one stage of the "
    "perturbation program, not completion of heat/initial optimization or physical-policy adoption. "
    "The supplementary cost-start directional finite differences remain failed; original zero-point "
    "acceptance checks, starts, tolerances and final KKT checks are unchanged. This continuation "
    "records the original solver's own outcome without certifying the extra conditioning probe.",
)


class FirstTrialComplete(Exception):
    """Finish the ordinary feasibility preflight before any new reverse solve."""


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def key(point):
    return tuple(np.asarray(point).tolist())


checks = Checks(on_update=save)
report["checks"], report["metrics"] = checks.items, checks.metrics
save()
try:
    case = CASES["perturbation_trajectory"]
    ocean = ResearchOcean(config, case)
    initial_ref = zero["initial_snapshot"]
    assert hashlib.sha256(Path(initial_ref["path"]).read_bytes()).hexdigest() == initial_ref["sha256"]
    with np.load(initial_ref["path"]) as archive:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )
    response = Response(ocean, control_indices(case), config)
    provider = response.finite_provider()
    target = audit["target_overturning_sv"]
    assert target == 0.9 * audit["baseline_overturning_sv"]
    report["target_overturning_sv"] = target
    point = jnp.zeros(4, dtype=jnp.float64)
    values = {key(point): audit["value"]}
    gradients = {key(point): (audit["value"], jnp.asarray(audit["gradient"]))}
    endpoints = {key(point): next(ref for ref in zero["state_snapshots"] if ref["label"] == "state-3600-base")}
    preflight_path = root / "public-tke-terminal-constraint-first-trial/result.json"
    if not first_trial_only and preflight_path.exists():
        preflight = json.loads(preflight_path.read_text())
        assert preflight["status"] == "measured" and preflight["config"] == config
        assert all(item["passed"] for item in preflight["checks"])
        assert preflight["producer"] == raw_parent["producer"] and preflight["parents"] == report["parents"]
        assert len(preflight["evaluations"]) == 1 and preflight["evaluations"][0]["status"] == "completed"
        cached = preflight["evaluations"][0]
        reference = cached["endpoint"]
        assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
        values[tuple(cached["controls"])], endpoints[tuple(cached["controls"])] = cached["value"], reference
        report["first_trial_reuse"] = dict(
            path=str(preflight_path), sha256=hashlib.sha256(preflight_path.read_bytes()).hexdigest()
        )
    for cached in raw_parent["evaluations"]:
        if cached["status"] != "completed":
            continue
        record = cached["endpoint"]
        assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
        identity = tuple(cached["controls"])
        values[identity], endpoints[identity] = cached["value"], record
    for cached in raw_parent["gradients"]:
        assert cached["status"] == "completed" and cached["ordinary_endpoint_changed_fields"] == []
        record = cached["physical_initial_cotangent"]
        assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
        gradients[tuple(cached["controls"])] = cached["value"], jnp.asarray(cached["gradient"])
    report["retained_completed_gradients"] = len(raw_parent["gradients"])
    report["retained_completed_trials"] = sum(row["status"] == "completed" for row in raw_parent["evaluations"]) + 1
    active_gradient = {}

    def snapshot(path, carry, parameters):
        arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
        arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
        arrays.update(
            {"parameter_" + name: np.asarray(value) for name, value in parameters.items() if value is not None}
        )
        np.savez_compressed(path, **arrays)
        return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    class CachedConstraint(TerminalFeature):
        def __call__(self, z):
            identity = key(z)
            if identity in values:
                return jnp.asarray(values[identity])
            if not report["original_prefix_replayed"]:
                assert list(identity) == replay["interrupted_next_control"]
                assert report["progress"] == replay["progress"]
                report["original_prefix_replayed"] = True
                save()
            provider.activate("forward")
            row = dict(controls=list(identity), status="running", observations=[])
            report["evaluations"].append(row)
            save()
            carry, parameters = provider.controls(z, 0, 0)
            for step in range(1, 3601):
                carry, _ = ocean.prepared.step(carry, parameters=parameters)
                ocean.prepared.check_status(carry)
                if step in (1200, 2400, 3600):
                    observed = ocean.observe(carry)
                    row["observations"].append(
                        dict(step=step, heat=float(observed[ocean.heat_index]), amoc=float(observed[ocean.amoc_index]))
                    )
                if step % 360 == 0:
                    row["step"] = step
                    save()
                    print(json.dumps(dict(kind="value", evaluation=len(report["evaluations"]), step=step)), flush=True)
            value = float(target - observed[ocean.amoc_index])
            endpoints[identity] = snapshot(
                directory / f"trial-{len(report['evaluations'])}-final.npz", carry, parameters
            )
            values[identity] = value
            row.update(status="completed", value=value, endpoint=endpoints[identity])
            save()
            if first_trial_only:
                report["first_trial_feasible"] = bool(value >= -1e-8 and np.linalg.norm(z) <= 1 + 1e-8)
                checks.require(
                    "first feasibility trial inside radius", float(jnp.linalg.norm(z)) <= 1 + 1e-9, list(identity)
                )
                ocean.check_controls(response.full(z), checks)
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
                raise FirstTrialComplete
            return jnp.asarray(value)

        def value_and_grad(self, z):
            identity = key(z)
            if identity in gradients:
                report.setdefault("gradient_reuses", []).append(list(identity))
                save()
                values[identity] = gradients[identity][0]
                return jnp.asarray(gradients[identity][0]), gradients[identity][1]
            assert not first_trial_only, "The feasibility preflight must not request a new adjoint"
            row = dict(controls=list(identity), status="running")
            report["gradients"].append(row)
            active_gradient.clear()
            active_gradient.update(row=row, point=z)
            save()
            value, gradient = super().value_and_grad(z)
            assert np.isfinite(value) and np.isfinite(gradient).all()
            if identity in values:
                assert np.isclose(value, values[identity], rtol=1e-12, atol=1e-10)
            assert np.allclose(
                np.asarray(row["full_control_gradient"])[list(control_indices(case))], gradient, rtol=1e-10, atol=1e-10
            )
            values[identity] = float(value)
            gradients[identity] = (float(value), gradient)
            row.update(status="completed", value=float(value), gradient=np.asarray(gradient).tolist())
            save()
            return value, gradient

    feature = CachedConstraint(response, ocean.amoc_index, scale=-1, offset=target)
    initial, parameters = provider.controls(point, 0, 0)
    state_bytes = sum(leaf.size * leaf.dtype.itemsize for leaf in jax.tree.leaves(initial))
    original_reverse = feature.driver.value_and_grad

    def observer(index, carry):
        step = index + 1
        if step % 360 == 0:
            active_gradient["row"]["forward_step"] = step
            save()
            print(json.dumps(dict(kind="gradient", evaluation=len(report["gradients"]), step=step)), flush=True)

    def retain(*args, **kwargs):
        kwargs.update(observer=observer, max_checkpoint_ram_bytes=84 * state_bytes)
        result = original_reverse(*args, **kwargs)
        row, z = active_gradient["row"], active_gradient["point"]
        arrays = {
            name: np.asarray(value)
            for name, value in result.gradient.variables.items()
            if value.dtype != jax.dtypes.float0
        }
        arrays.update({"parameter_" + name: np.asarray(value) for name, value in result.parameter_gradient.items()})
        assert all(np.isfinite(value).all() for value in arrays.values())
        path = directory / f"gradient-{len(report['gradients'])}-physical-cotangent.npz"
        np.savez_compressed(path, **arrays)
        row["physical_initial_cotangent"] = dict(
            path=str(path),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            float0_variables=[
                name for name, value in result.gradient.variables.items() if value.dtype == jax.dtypes.float0
            ],
        )
        _, pullback = jax.vjp(ocean.controls, response.full(z))
        row["full_control_gradient"] = np.asarray(pullback((result.gradient, result.parameter_gradient))[0]).tolist()
        assert np.isfinite(row["full_control_gradient"]).all()
        row["checkpoint_statistics"] = result.statistics
        if key(z) in endpoints:
            reference = endpoints[key(z)]
            assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
            with np.load(reference["path"]) as archive:
                changed = [
                    name for name, value in result.final.variables.items() if not np.array_equal(value, archive[name])
                ]
            row["ordinary_endpoint_changed_fields"] = changed
            assert not changed, changed
        save()
        return result

    feature.driver.value_and_grad = retain

    def progress(measurement):
        report["progress"].append(measurement)
        save()

    fit, diagnostic = constrained_minimum(feature, point, on_iteration=progress, on_evaluation=progress)
    checks.require(
        "resolved positive overturning",
        audit["baseline_overturning_sv"] > 1e-5,
        dict(baseline_sv=audit["baseline_overturning_sv"]),
    )
    checks.require(
        "ten-percent overturning target", diagnostic["success"] and diagnostic["slack_sv"] >= -1e-5, diagnostic
    )
    checks.require("minimum-cost stationarity", diagnostic["stationarity_residual"] < 1e-3, diagnostic)
    checks.require("constraint complementarity", np.max(np.abs(diagnostic["complementarity"])) < 1e-3, diagnostic)
    ocean.check_controls(response.full(fit), checks)
    if key(fit) not in endpoints:
        report["phase"] = "independent_ordinary_endpoint"
        values.pop(key(fit), None)
        feature(fit)
    final_ref = endpoints[key(fit)]
    assert hashlib.sha256(Path(final_ref["path"]).read_bytes()).hexdigest() == final_ref["sha256"]
    with np.load(final_ref["path"]) as archive:
        assert archive["failure_code"] == 0
        final = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )
    observed = ocean.observe(final)
    checks.close(
        "independent ordinary constraint endpoint",
        target - observed[ocean.amoc_index],
        diagnostic["slack_sv"],
        rtol=1e-10,
        atol=1e-9,
    )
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
    report["metrics"].update(
        minimum_cost_controls=fit.tolist(),
        minimum_scaled_cost=float(0.5 * fit @ fit),
        constrained_optimizer=diagnostic,
        target_overturning_sv=target,
    )
    report.update(
        status="passed" if all(check["passed"] for check in checks.items) else "failed",
        completed_constrained_optimization=True,
        phase="complete",
        ordinary_endpoint=final_ref,
    )
    save()
except FirstTrialComplete:
    report.update(status="measured", phase="complete")
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
