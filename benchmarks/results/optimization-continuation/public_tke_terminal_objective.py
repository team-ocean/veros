"""Verify the public ten-year terminal heat derivative before optimization."""

from pathlib import Path
import gc
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "public-tke-annual-parity/result.json"
annual = json.loads(parent.read_text())
assert annual["status"] == "passed"
initial_ref = next(row for row in annual["cases"] if row["config"]["tke_policy"] == "positive_diffusion")[
    "preparation"
]["reference"]
directory = root / "public-tke-terminal-objective"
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
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from veros.checkpointing import BinomialSchedule, CheckpointedIntegrator, validate_schedule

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
    initial_snapshot=initial_ref,
    provenance=collect(config, source_directory=directory / "sources"),
    phase="tangent_and_complete_forcing_pairs",
    checks=[],
    measurements=[],
    state_snapshots=[],
    retained_epsilons=[1e-7, 3e-8],
    completed_case=False,
    optimization_run=False,
    scope="Public terminal heat loss with the original four trajectory forcing controls and full 3600-day "
    "response. Reuse a prepared state independently reproduced by fresh public preparation. Check daily "
    "native status, two complete selected-scale finite-difference pairs, and a direct terminal checkpoint "
    "adjoint. Intermediate observations are diagnostics. The original coarse scale sweep and dependent "
    "optimization program are not completed by this selected-scale derivative preflight.",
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
    point = jnp.zeros(4, dtype=jnp.float64)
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
    baseline = float(mean_feature(value[None, :], ocean.heat_index, "trajectory"))
    loss_tangent = -row["heat_jvp"]
    check(
        "terminal heat two-scale finite-difference plateau",
        sum(s["heat_passed"] for s in row["finite_differences"]) >= 2,
    )
    report["terminal_loss"] = dict(
        baseline_heat=baseline,
        value=0.0,
        tangent=loss_tangent,
        selected_scale_remainders=[
            abs(-(s["heat_plus"] - baseline) - s["epsilon"] * loss_tangent) for s in row["finite_differences"]
        ],
        coarse_scale_audit_complete=False,
    )
    expected = report["state_snapshots"][-5]
    assert expected["label"] == "state-3600-base"
    del base, tangent, dp, pairs, updated, plus, minus, pp, pm, value, product, pv, mv, fd
    provider.activate("adjoint")
    gc.collect()
    report["phase"] = "terminal_checkpoint_adjoint"
    save()
    (initial, parameters), pullback = jax.vjp(lambda z: provider.controls(z, 0, 0), point)
    initial, parameters = provider.controls(point, 0, 0)
    state_bytes = sum(leaf.size * leaf.dtype.itemsize for leaf in jax.tree.leaves(initial))
    report["checkpoint_payload_budget_bytes"] = 84 * state_bytes

    def terminal(carry):
        return -(mean_feature(ocean.observe(carry)[None, :], ocean.heat_index, "trajectory") - baseline)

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

    driver = CheckpointedIntegrator(ocean.prepared, terminal_objective=terminal)
    reverse_started = time.perf_counter()
    result = driver.value_and_grad(
        initial,
        n_steps=3600,
        parameters=parameters,
        schedule=BinomialSchedule(3600, ram_checkpoints=84),
        max_checkpoint_ram_bytes=84 * state_bytes,
        observer=observer,
    )
    gradient = pullback((result.gradient, result.parameter_gradient))[0]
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
        "terminal objective canonical primal",
        np.isclose(float(result.value), 0.0, rtol=0, atol=1e-10),
        value=float(result.value),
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
