"""Run the accepted-point public adjoint only after resolving its selected scales."""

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
        "public-tke-terminal-accepted-point",
        "public-tke-terminal-accepted-point-finer",
    )
]
previous, finer = (json.loads(path.read_text()) for path in paths)
assert previous["status"] == "stopped_derivative_gate" and finer["status"] == "passed"
assert finer["parent"]["sha256"] == hashlib.sha256(paths[0].read_bytes()).hexdigest()
assert sum(sample["heat_passed"] for sample in finer["retained_terminal_samples"]) >= 2
for name, digest in previous["provenance"]["source_sha256"].items():
    if name.startswith("veros/") or name.startswith("benchmarks/ad_demos/") and not name.endswith("/triage.py"):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
directory = root / "public-tke-terminal-accepted-point-adjoint"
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
    control_point=previous["control_point"],
    direction=previous["direction"],
    checks=[],
    phase="terminal_checkpoint_adjoint",
    completed_case=False,
    scope="Actual public terminal-feature value/gradient call at the accepted heat-optimizer point after "
    "two source-bound terminal finite-difference scales pass. Reuse the saved tangent and complete "
    "canonical carry for independent checks. Save physical initial-carry/parameter cotangents and full "
    "control pullback for this same point. No new tangent, finite-difference curve or optimizer step.",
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
    baseline = previous["terminal_loss"]["baseline_heat"]
    loss = previous["terminal_loss"]["value"]
    tangent = previous["terminal_loss"]["tangent"]
    feature = response.terminal_feature(ocean.heat_index, scale=-1, offset=baseline)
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
    report.update(
        status="passed",
        phase="complete",
        cotangent_reuse_verified=all(row["passed"] for row in report["supporting_checks"]),
    )
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
