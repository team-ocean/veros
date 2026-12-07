"""Verify the terminal derivative at the accepted original heat-optimizer point."""

from pathlib import Path
import gc
import hashlib
import json
import os
import sys
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "public-tke-annual-parity/result.json"
annual = json.loads(parent.read_text())
assert annual["status"] == "passed"
first_path = root / "public-tke-terminal-heat-first-step/result.json"
first = json.loads(first_path.read_text())
assert first["status"] == "passed" and all(c["passed"] for c in first["checks"])
zero_path = root / "public-tke-terminal-objective/result.json"
zero = json.loads(zero_path.read_text())
assert zero["status"] == "passed"

initial_ref = next(row for row in annual["cases"] if row["config"]["tke_policy"] == "positive_diffusion")[
    "preparation"
]["reference"]
directory = root / "public-tke-terminal-accepted-point"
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
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research import control_indices, mean_feature
from benchmarks.ad_demos.finite_response import TerminalFeature
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from veros.checkpointing import BinomialSchedule, validate_schedule

started = time.perf_counter()
config = dict(
    setup="global_4deg",
    physics="default",
    mode="study",
    steps=3600,
    spinup_steps=0,
    neutral_policy="nonstable",
    tke_policy="positive_diffusion",
    ram_checkpoints=84,
    disk_checkpoints=0,
    device="gpu",
)
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    optimizer_parent=dict(path=str(first_path), sha256=hashlib.sha256(first_path.read_bytes()).hexdigest()),
    zero_point_parent=dict(path=str(zero_path), sha256=hashlib.sha256(zero_path.read_bytes()).hexdigest()),
    initial_snapshot=initial_ref,
    provenance=collect(config, source_directory=directory / "sources"),
    phase="tangent_and_complete_forcing_pairs",
    checks=[],
    measurements=[],
    state_snapshots=[],
    retained_epsilons=[1e-7, 3e-8],
    completed_case=False,
    optimization_run=False,
    scope="Public terminal heat loss at the first accepted original optimizer point, with its original "
    "zero-point heat baseline and four forcing controls. Check a full 3600-day tangent and two complete "
    "forcing pairs with daily native status. Stop before reverse work if selected terminal scales fail. "
    "Otherwise call the actual terminal-feature adapter and retain physical initial-carry/parameter "
    "cotangents and the full control pullback for reuse at this same point. Intermediate observations "
    "are diagnostics; this selected-scale check does not complete the remaining optimizer iterations.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def check(name, passed, **detail):
    report["checks"].append(dict(name=name, passed=bool(passed), detail=detail))
    save()
    assert passed, (name, detail)


def snapshot(label, carry, parameters, tangent=None):
    path = directory / f"{label}.npz"
    assert not path.exists()
    arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
    arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
    arrays.update({"parameter_" + name: np.asarray(value) for name, value in parameters.items() if value is not None})
    if tangent is not None:
        arrays.update(
            {
                "tangent_" + name: np.asarray(value)
                for name, value in tangent.variables.items()
                if value.dtype != jax.dtypes.float0
            }
        )
    np.savez_compressed(path, **arrays)
    ref = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), label=label)
    report["state_snapshots"].append(ref)
    save()
    return ref


save()
try:
    case = CASES["perturbation_trajectory"]
    indices = control_indices(case)
    assert tuple(indices) == (2, 3, 6, 7)
    ocean = ResearchOcean(config, case)
    path = Path(initial_ref["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == initial_ref["sha256"]
    with np.load(path) as archive:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )
    provider = Response(ocean, indices, config).finite_provider()
    provider.activate("tangent")
    point = jnp.asarray(first["heat_controls"], dtype=jnp.float64)
    direction = jnp.arange(1, 5, dtype=point.dtype)
    direction /= jnp.linalg.norm(direction)
    (_, parameters), (tangent, dp) = jax.jvp(lambda z: provider.controls(z, 0, 0), (point,), (direction,))
    base, parameters = provider.controls(point, 0, 0)
    pairs = []
    for epsilon in report["retained_epsilons"]:
        plus, pp = provider.controls(point + epsilon * direction, 0, 0)
        minus, pm = provider.controls(point - epsilon * direction, 0, 0)
        pairs.append((epsilon, plus, pp, minus, pm))
    report.update(
        control_indices=list(indices),
        control_point=np.asarray(point).tolist(),
        direction=np.asarray(direction).tolist(),
        response_settings=dict(ocean.sim.state.settings.items()),
        schedule_candidates=[
            dict(ram_capacity=n, statistics=validate_schedule(BinomialSchedule(3600, ram_checkpoints=n)))
            for n in (32, 64, 80, 84, 85, 96, 128)
        ],
    )
    save()
    for step in range(1, 3601):
        _, tangent = provider.tangent_step(base, parameters, tangent, dp)
        base, _ = ocean.prepared.step(base, parameters=parameters)
        updated = []
        for epsilon, plus, pp, minus, pm in pairs:
            plus, _ = ocean.prepared.step(plus, parameters=pp)
            minus, _ = ocean.prepared.step(minus, parameters=pm)
            updated.append((epsilon, plus, pp, minus, pm))
        pairs = updated
        codes = np.asarray(
            jnp.stack([base.failure_code] + [c.failure_code for pair in pairs for c in (pair[1], pair[3])])
        )
        if np.any(codes):
            report.update(native_failure_step=step, native_failure_codes=codes.tolist())
            snapshot(f"failure-{step}-base", base, parameters, tangent)
            raise RuntimeError(f"Native status failed at response day {step}: {codes}")
        if step % 360 == 0 or step in (1200, 2400):
            report["forward_step"] = step
            save()
            print(json.dumps(dict(phase=report["phase"], step=step)), flush=True)
        if step not in (1200, 2400, 3600):
            continue
        value, product = jax.jvp(ocean.observe, (base,), (tangent,))
        row = dict(step=step, finite_differences=[])
        for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
            row[name + "_value"] = float(value[index])
            row[name + "_jvp"] = float(product[index])
        for epsilon, plus, pp, minus, pm in pairs:
            pv, mv = ocean.observe(plus), ocean.observe(minus)
            fd = (pv - mv) / (2 * epsilon)
            sample = dict(epsilon=epsilon)
            for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
                sample.update(
                    {
                        name: float(fd[index]),
                        name + "_plus": float(pv[index]),
                        name + "_minus": float(mv[index]),
                        name + "_passed": bool(np.isclose(fd[index], product[index], rtol=2e-3, atol=1e-8)),
                    }
                )
            row["finite_differences"].append(sample)
        report["measurements"].append(row)
        snapshot(f"state-{step}-base", base, parameters, tangent)
        for epsilon, plus, pp, minus, pm in pairs:
            snapshot(f"state-{step}-plus-{epsilon}", plus, pp)
            snapshot(f"state-{step}-minus-{epsilon}", minus, pm)
    point_heat = float(mean_feature(value[None, :], ocean.heat_index, "trajectory"))
    baseline = zero["terminal_loss"]["baseline_heat"]
    point_loss = -(point_heat - baseline)
    loss_tangent = -row["heat_jvp"]
    report["terminal_loss"] = dict(
        baseline_heat=baseline,
        value=point_loss,
        tangent=loss_tangent,
        selected_scale_remainders=[
            abs(-(s["heat_plus"] - point_heat) - s["epsilon"] * loss_tangent) for s in row["finite_differences"]
        ],
        coarse_scale_audit_complete=False,
    )
    matches = sum(s["heat_passed"] for s in row["finite_differences"])
    report["checks"].append(
        dict(
            name="terminal heat two-scale finite-difference plateau", passed=matches >= 2, detail=dict(matches=matches)
        )
    )
    if matches < 2:
        report.update(status="stopped_derivative_gate", phase="terminal_preflight_failed", reverse_run=False)
        save()
        sys.exit(0)
    expected = report["state_snapshots"][-5]
    assert expected["label"] == "state-3600-base"
    accepted = next(r for r in first["evaluations"] if np.array_equal(r["controls"], point))
    original_final = accepted["snapshots"][-1]
    path = Path(original_final["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == original_final["sha256"]
    with np.load(path) as archive:
        changed = [
            name for name, actual in base.variables.items() if not np.array_equal(np.asarray(actual), archive[name])
        ]
    check("accepted optimizer point canonical primal", not changed, changed=changed)
    del base, tangent, dp, pairs, updated, plus, minus, pp, pm, value, product, pv, mv, fd
    provider.activate("adjoint")
    gc.collect()
    report["phase"] = "terminal_checkpoint_adjoint"
    save()
    initial, parameters = provider.controls(point, 0, 0)
    state_bytes = sum(leaf.size * leaf.dtype.itemsize for leaf in jax.tree.leaves(initial))
    report["checkpoint_payload_budget_bytes"] = 84 * state_bytes

    def observer(index, carry):
        step = index + 1
        if step % 360 == 0 or step in (1200, 2400):
            report["checkpoint_forward_step"] = step
            if step in (1200, 2400, 3600):
                observation = ocean.observe(carry)
                report.setdefault("checkpoint_observations", []).append(
                    dict(
                        step=step, heat=float(observation[ocean.heat_index]), amoc=float(observation[ocean.amoc_index])
                    )
                )
            save()
            print(json.dumps(dict(phase=report["phase"], step=step)), flush=True)

    feature = provider.response.terminal_feature(ocean.heat_index, scale=-1, offset=baseline)
    assert isinstance(feature, TerminalFeature)
    original_gradient = feature.driver.value_and_grad
    captured = {}

    def retain_cotangents(*args, **kwargs):
        kwargs.update(observer=observer, max_checkpoint_ram_bytes=84 * state_bytes)
        result = original_gradient(*args, **kwargs)
        captured["result"] = result
        path = directory / "physical-initial-cotangent.npz"
        floating = {
            name: np.asarray(value)
            for name, value in result.gradient.variables.items()
            if value.dtype != jax.dtypes.float0
        }
        floating.update({"parameter_" + name: np.asarray(value) for name, value in result.parameter_gradient.items()})
        np.savez_compressed(path, **floating)
        report["physical_initial_cotangent"] = dict(
            path=str(path),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            float0_variables=[
                name for name, value in result.gradient.variables.items() if value.dtype == jax.dtypes.float0
            ],
        )
        full, full_pullback = jax.vjp(ocean.controls, provider.response.full(point))
        del full
        complete = full_pullback((result.gradient, result.parameter_gradient))[0]
        report["full_control_gradient"] = np.asarray(complete).tolist()
        save()
        return result

    feature.driver.value_and_grad = retain_cotangents
    reverse_started = time.perf_counter()
    objective_value, gradient = feature.value_and_grad(point)
    result = captured["result"]
    jax.block_until_ready(gradient)
    contraction = float(jnp.vdot(gradient, direction))
    report.update(
        gradient=np.asarray(gradient).tolist(),
        adjoint_contraction=contraction,
        checkpoint_statistics=result.statistics,
        checkpoint_seconds=time.perf_counter() - reverse_started,
    )
    check("finite terminal gradient", np.isfinite(gradient).all())
    check(
        "full control pullback agrees on forcing controls",
        np.allclose(np.asarray(report["full_control_gradient"])[list(indices)], gradient, rtol=1e-10, atol=1e-10),
    )
    check(
        "terminal objective canonical primal",
        np.isclose(float(objective_value), point_loss, rtol=1e-12, atol=1e-10),
        value=float(objective_value),
        expected=point_loss,
    )
    check(
        "terminal forward reverse derivative",
        np.isclose(contraction, loss_tangent, rtol=1e-5, atol=1e-9),
        adjoint=contraction,
        tangent=loss_tangent,
    )
    with np.load(expected["path"]) as archive:
        changed = [
            name
            for name, actual in result.final.variables.items()
            if not np.array_equal(np.asarray(actual), archive[name])
        ]
    check("terminal canonical replay every field", not changed, changed=changed)
    report.update(status="passed", phase="complete")
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
