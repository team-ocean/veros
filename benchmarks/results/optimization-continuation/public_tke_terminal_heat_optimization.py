"""Complete the remaining original terminal-heat descent iterations."""

from pathlib import Path
import ast
import hashlib
import json
import os
import time
import traceback
import zipfile

root = Path(__file__).resolve().parent
paths = [
    root / name / "result.json"
    for name in (
        "public-tke-terminal-objective",
        "public-tke-terminal-heat-second-step",
        "public-tke-terminal-scale-audit",
    )
]
zero, preflight, audit = [json.loads(path.read_text()) for path in paths]
assert all(
    item["status"] == "passed" and all(check["passed"] for check in item["checks"]) for item in (zero, preflight, audit)
)
assert zero["config"] == preflight["config"] == audit["config"]
assert audit["parent"]["sha256"] == hashlib.sha256(paths[0].read_bytes()).hexdigest()
for record in preflight["parents"]:
    assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
first_ref = next(record for record in preflight["parents"] if Path(record["path"]).parent.name == "public-tke-terminal-heat-first-step")
first = json.loads(Path(first_ref["path"]).read_text())
assert first["heat_loss_history"] == preflight["heat_loss_history"][:2]
previous_steps = first["progress"][-1]["accepted_steps"] + preflight["progress"][-1]["accepted_steps"]
assert len(previous_steps) == 2
checkpoint_name = "veros/checkpointing.py"
checkpoint_digest = hashlib.sha256(Path(checkpoint_name).read_bytes()).hexdigest()
checkpoint_transfer_verification = None
if checkpoint_digest != preflight["provenance"]["source_sha256"][checkpoint_name]:
    proof_path = root / "checkpoint-bulk-production-verification-focused/result.json"
    proof = json.loads(proof_path.read_text())
    assert proof["status"] == "passed" and proof["regressions"]["returncode"] == 0
    assert proof["only_two_transfer_assignments_changed"]
    assert proof["production_class_matches_native_prototype"] and proof["native_bitwise_parity_verified"]
    assert proof["before_source"]["sha256"] == preflight["provenance"]["source_sha256"][checkpoint_name]
    assert proof["after_source"]["sha256"] == checkpoint_digest
    for record in [proof["producer"], proof["before_source"], proof["after_source"], *proof["parents"]]:
        assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
    checkpoint_transfer_verification = dict(path=str(proof_path), sha256=hashlib.sha256(proof_path.read_bytes()).hexdigest())
for name, digest in preflight["provenance"]["source_sha256"].items():
    if (name.startswith("veros/") and name not in ("veros/adjustment.py", "veros/ocean_response.py", checkpoint_name)) or name.startswith("benchmarks/ad_demos/") and not name.endswith(("/triage.py", "/inverse.py")):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
with zipfile.ZipFile(preflight["provenance"]["source_snapshot"]) as archive:
    old_inverse = ast.parse(archive.read("benchmarks/ad_demos/inverse.py"))
new_inverse = ast.parse(Path("benchmarks/ad_demos/inverse.py").read_text())
for module in (old_inverse, new_inverse):
    module.body = [node for node in module.body if not isinstance(node, ast.FunctionDef) or node.name != "constrained_minimum"]
assert ast.dump(old_inverse, include_attributes=False) == ast.dump(new_inverse, include_attributes=False)
directory = root / "public-tke-terminal-heat-optimization"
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
from benchmarks.ad_demos.common import Checks, descend
from benchmarks.ad_demos.finite_response import TerminalFeature
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from veros.adjustment import ImplicitResponse
from veros.ocean_response import OceanMap


def reject_adjusted_response(*args, **kwargs):
    raise AssertionError("Finite terminal optimization must not construct an adjusted response")


ImplicitResponse.__init__ = OceanMap.__init__ = reject_adjusted_response

started = time.perf_counter()
config = zero["config"]
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    provenance=collect(config, source_directory=directory / "sources"),
    control_indices=[2, 3, 6, 7],
    evaluations=[],
    gradients=[],
    progress=[],
    checks=[],
    completed_case=False,
    completed_heat_optimization=False,
    completed_prior_heat_iterations=2,
    original_heat_iteration_limit=8,
    checkpoint_transfer_verification=checkpoint_transfer_verification,
    source_compatibility="Finite model kernels, controls, observations, derivative and descent logic match the second heat stage. The checkpoint module is unchanged or bound to the exact two-assignment transfer proof and bitwise native parity. Changes in unused constrained_minimum are excluded by AST comparison. The two unused adjusted-response modules are excluded from the source match, and their constructors are replaced by hard failures to verify that this finite program never uses them.",
    gradient_method="public terminal checkpoint adjoint",
    scope="The remaining six original radius-one terminal-heat descent iterations, or its unchanged "
    "stopping rule. Reuse two completed iterations and exact compatible ordinary endpoints. Retain "
    "necessary physical initial-state and parameter cotangents, all ordinary trial endpoints, final "
    "gradient diagnostics and all original budgets. This completes one optimization stage only.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def key(z):
    return tuple(np.asarray(z).tolist())


def reference(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


checks = Checks(on_update=save)
report["checks"], report["metrics"] = checks.items, checks.metrics
save()
try:
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    initial_ref = zero["initial_snapshot"]
    assert hashlib.sha256(Path(initial_ref["path"]).read_bytes()).hexdigest() == initial_ref["sha256"]
    with np.load(initial_ref["path"]) as data:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(data[name]) for name in ocean.initial.variables.fields()}
        )
    report["fixed_preparation_steps"] = int(float(ocean.initial.variables.time) / ocean.dt)
    assert report["fixed_preparation_steps"] == 360
    response = Response(ocean, (2, 3, 6, 7), config)
    provider = response.finite_provider()
    baseline = zero["terminal_loss"]["baseline_heat"]
    point = jnp.asarray(preflight["heat_controls"])
    values = {key(point): preflight["heat_loss_history"][-1]}
    gradients = {}
    endpoints = {key(point): preflight["evaluations"][-1]["snapshots"][-1]}
    assert len(preflight["heat_loss_history"]) == 3

    def snapshot(path, carry, parameters):
        arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
        arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
        arrays.update(
            {"parameter_" + name: np.asarray(value) for name, value in parameters.items() if value is not None}
        )
        np.savez_compressed(path, **arrays)
        return reference(path)

    class Heat(TerminalFeature):
        gradient_method = report["gradient_method"]

        def __init__(self):
            super().__init__(response, ocean.heat_index, scale=-1, offset=baseline)

        def __call__(self, z):
            identity = key(z)
            if identity in values:
                return jnp.asarray(values[identity])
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
            value = float(-(observed[ocean.heat_index] - baseline))
            endpoints[identity] = snapshot(
                directory / f"trial-{len(report['evaluations'])}-final.npz", carry, parameters
            )
            values[identity] = value
            row.update(status="completed", value=value, endpoint=endpoints[identity])
            save()
            return jnp.asarray(value)

        def value_and_grad(self, z):
            identity = key(z)
            if identity in gradients:
                report.setdefault("gradient_reuses", []).append(list(identity))
                save()
                value, gradient = gradients[identity]
                return jnp.asarray(value), gradient
            row = dict(controls=list(identity), status="running")
            report["gradients"].append(row)
            save()
            driver = self.driver.value_and_grad
            initial, _ = provider.controls(z, 0, 0)
            state_bytes = sum(leaf.size * leaf.dtype.itemsize for leaf in jax.tree.leaves(initial))

            def observer(index, carry):
                if (index + 1) % 360 == 0:
                    row["forward_step"] = index + 1
                    save()
                    print(json.dumps(dict(kind="adjoint", evaluation=len(report["gradients"]), step=index + 1)), flush=True)

            def retained(*args, **kwargs):
                result = driver(*args, **dict(kwargs, observer=observer, max_checkpoint_ram_bytes=84 * state_bytes))
                arrays = {name: np.asarray(value) for name, value in result.gradient.variables.items() if value.dtype != jax.dtypes.float0}
                arrays.update({"parameter_" + name: np.asarray(value) for name, value in result.parameter_gradient.items()})
                assert all(np.isfinite(value).all() for value in arrays.values())
                path = directory / f"gradient-{len(report['gradients'])}-physical-cotangent.npz"
                np.savez_compressed(path, **arrays)
                row["physical_initial_cotangent"] = reference(path)
                row["checkpoint_statistics"] = result.statistics
                if identity in endpoints:
                    record = endpoints[identity]
                    assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
                    with np.load(record["path"]) as data:
                        changed = [name for name, value in result.final.variables.items() if not np.array_equal(value, data[name])]
                    row["ordinary_endpoint_changed_fields"] = changed
                    assert not changed, changed
                final_path = directory / f"gradient-{len(report['gradients'])}-final.npz"
                _, parameters = provider.controls(z, 0, 0)
                row["endpoint"] = snapshot(final_path, result.final, parameters)
                endpoints[identity] = row["endpoint"]
                save()
                return result

            self.driver.value_and_grad = retained
            begin = time.perf_counter()
            try:
                value, gradient = super().value_and_grad(z)
                jax.block_until_ready(gradient)
            finally:
                self.driver.value_and_grad = driver
            assert np.isfinite(value) and np.isfinite(gradient).all()
            if identity in values:
                assert np.isclose(value, values[identity], rtol=1e-12, atol=1e-10)
            gradients[identity], values[identity] = (float(value), gradient), float(value)
            row.update(status="completed", value=float(value), gradient=np.asarray(gradient).tolist(), seconds=time.perf_counter() - begin)
            save()
            return value, gradient

    def progress(measurement):
        report["progress"].append(measurement)
        save()

    function, diagnostic = Heat(), {}
    fit, history = descend(function, point, iterations=6, radius=1, diagnostics=diagnostic, on_iteration=progress)
    complete_history = preflight["heat_loss_history"][:-1] + history
    diagnostic["max_iterations"] = 8
    diagnostic["accepted_iterations"] += len(previous_steps)
    diagnostic["accepted_steps"] = previous_steps + diagnostic["accepted_steps"]
    checks.require("bounded heat redistribution improves", complete_history[-1] < complete_history[0] - 1e-6, complete_history)
    checks.require("admissible forcing norm", float(jnp.linalg.norm(fit)) <= 1 + 1e-9, fit.tolist())
    ocean.check_controls(response.full(fit), checks)
    final_ref = endpoints[key(fit)]
    assert hashlib.sha256(Path(final_ref["path"]).read_bytes()).hexdigest() == final_ref["sha256"]
    with np.load(final_ref["path"]) as data:
        area = float(jnp.sum(ocean.area))
        checks.close("applied heat redistribution budget", data["research_heat_input"] / (20 * area * 3600 * ocean.dt), 0, atol=1e-8)
        checks.close("applied salinity redistribution budget", data["research_salt_input"] / (3.5e-6 * area * 3600 * ocean.dt), 0, atol=1e-8)
    report["metrics"].update(heat_controls=fit.tolist(), heat_loss_history=complete_history, heat_optimizer=diagnostic)
    report.update(
        status="passed" if all(item["passed"] for item in checks.items) else "failed",
        completed_heat_optimization=True,
    )
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
