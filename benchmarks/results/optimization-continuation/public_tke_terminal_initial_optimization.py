"""Complete the original eight-step initial-state heat optimization."""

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
        "public-tke-terminal-initial-jacobian",
        "public-tke-terminal-initial-scale-audit",
    )
]
zero, preflight, audit = [json.loads(path.read_text()) for path in paths]
assert all(
    item["status"] == "passed" and all(check["passed"] for check in item["checks"]) for item in (zero, preflight, audit)
)
assert zero["config"] == preflight["config"] == audit["config"]
assert audit["parent"]["sha256"] == hashlib.sha256(paths[1].read_bytes()).hexdigest()
for name, digest in preflight["provenance"]["source_sha256"].items():
    if name.startswith("veros/") or name.startswith("benchmarks/ad_demos/") and not name.endswith("/triage.py"):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
directory = root / "public-tke-terminal-initial-optimization"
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
from benchmarks.ad_demos.finite_response import ObservationFunction
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = zero["config"]
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    provenance=collect(config, source_directory=directory / "sources"),
    control_indices=[0, 1],
    evaluations=[],
    gradients=[],
    progress=[],
    checks=[],
    completed_case=False,
    completed_initial_optimization=False,
    gradient_method="public two-column full-horizon control Jacobian",
    scope="Original initial-temperature/salinity terminal heat objective, radius-one normalized descent, "
    "all eight iterations or the original stopping rule, and final gradient diagnostics. Reuse "
    "the independently verified zero-point Jacobian. Necessary derivatives use the same public "
    "two-column method, measured at 473 seconds versus 665 seconds for a full checkpoint adjoint "
    "on this horizon. Save every observation Jacobian and ordinary accepted endpoint, and compare "
    "all final state fields when a derivative revisits an ordinary point. These timings are "
    "workload measurements, not an isolated cross-method benchmark or full case completion.",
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
    response = Response(ocean, (0, 1), config)
    provider = response.finite_provider()
    baseline = zero["terminal_loss"]["baseline_heat"]
    point = jnp.zeros(2, dtype=jnp.float64)
    values = {key(point): 0.0}
    gradients = {key(point): (0.0, jnp.asarray(preflight["negative_heat_initial_gradient"]))}
    endpoints = {key(point): next(ref for ref in preflight["snapshots"] if ref["label"] == "base-3600")}

    def snapshot(path, carry, parameters):
        arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
        arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
        arrays.update(
            {"parameter_" + name: np.asarray(value) for name, value in parameters.items() if value is not None}
        )
        np.savez_compressed(path, **arrays)
        return reference(path)

    class InitialHeat(ObservationFunction):
        gradient_method = report["gradient_method"]

        def __init__(self):
            pass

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
            row = dict(controls=list(identity), status="running", snapshots=[])
            report["gradients"].append(row)
            save()
            _, gradient_parameters = provider.controls(z, 0, 0)
            check_status, observe = ocean.prepared.check_status, provider.observe
            counter = [0]

            def checked(carry):
                check_status(carry)
                if not isinstance(carry.failure_code, jax.core.Tracer):
                    counter[0] += 1
                    if counter[0] % 360 == 0:
                        row["step"] = counter[0]
                        save()
                        print(
                            json.dumps(dict(kind="Jacobian", evaluation=len(report["gradients"]), step=counter[0])),
                            flush=True,
                        )

            def observed(carry):
                result = observe(carry)
                if not isinstance(carry.failure_code, jax.core.Tracer):
                    step = round((float(carry.variables.time) - float(ocean.initial.variables.time)) / ocean.dt)
                    if step in (1200, 2400, 3600):
                        saved = snapshot(
                            directory / f"gradient-{len(report['gradients'])}-{step}.npz", carry, gradient_parameters
                        )
                        row["snapshots"].append(dict(step=step, **saved))
                        if step == 3600 and identity in endpoints:
                            expected = endpoints[identity]
                            assert hashlib.sha256(Path(expected["path"]).read_bytes()).hexdigest() == expected["sha256"]
                            with np.load(expected["path"]) as data:
                                changed = [
                                    name
                                    for name, value in carry.variables.items()
                                    if not np.array_equal(value, data[name])
                                ]
                            row["ordinary_endpoint_changed_fields"] = changed
                            assert not changed, changed
                return result

            ocean.prepared.check_status, provider.observe = checked, observed
            begin = time.perf_counter()
            try:
                observations, columns = provider.jacobian(z)
                jax.block_until_ready(columns)
            finally:
                ocean.prepared.check_status, provider.observe = check_status, observe
            assert np.isfinite(columns).all() and np.isfinite(observations).all()
            value = float(-(observations[-1, ocean.heat_index] - baseline))
            gradient = -columns[:, -1, ocean.heat_index]
            if identity in values:
                assert np.isclose(value, values[identity], rtol=1e-12, atol=1e-10)
            path = directory / f"gradient-{len(report['gradients'])}-observations.npz"
            np.savez_compressed(path, values=np.asarray(observations), jacobian=np.asarray(columns))
            gradients[identity], values[identity] = (value, gradient), value
            row.update(
                status="completed",
                value=value,
                gradient=np.asarray(gradient).tolist(),
                observation_jacobian=reference(path),
                seconds=time.perf_counter() - begin,
            )
            save()
            return jnp.asarray(value), gradient

    def progress(measurement):
        report["progress"].append(measurement)
        save()

    function, diagnostic = InitialHeat(), {}
    fit, history = descend(function, point, iterations=8, radius=1, diagnostics=diagnostic, on_iteration=progress)
    checks.require("balanced initial perturbation improves", history[-1] < history[0] - 1e-6, history)
    checks.require("admissible initial-state norm", float(jnp.linalg.norm(fit)) <= 1 + 1e-9, fit.tolist())
    ocean.check_controls(response.full(fit), checks)
    report["metrics"].update(
        initial_perturbation=fit.tolist(),
        initial_perturbation_history=history,
        initial_perturbation_optimizer=diagnostic,
    )
    report.update(
        status="passed" if all(item["passed"] for item in checks.items) else "failed",
        completed_initial_optimization=True,
    )
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
