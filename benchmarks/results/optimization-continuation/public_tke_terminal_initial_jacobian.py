"""Verify the original initial-state heat gradients with grouped and streamed products."""

from pathlib import Path
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
parent = root / "public-tke-terminal-objective/result.json"
previous = json.loads(parent.read_text())
assert previous["status"] == "passed"
reverse_parent = root / "public-tke-terminal-overturning-audit/result.json"
reverse = json.loads(reverse_parent.read_text())
assert reverse["status"] == "passed" and reverse["cotangent_reuse_verified"]
assert reverse["config"] == previous["config"]
for name, digest in previous["provenance"]["source_sha256"].items():
    if name.startswith("veros/") or name == "benchmarks/ad_demos/research_ocean.py":
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
directory = root / "public-tke-terminal-initial-jacobian"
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
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

started = time.perf_counter()
config = previous["config"]
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    reverse_parent=dict(path=str(reverse_parent), sha256=hashlib.sha256(reverse_parent.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"),
    control_indices=[0, 1],
    checks=[],
    canonical_records=[],
    initial_pair_records=[],
    snapshots=[],
    phase="grouped_control_jacobian",
    completed_case=False,
    scope="Actual public two-column 3600-step Jacobian for the original initial-temperature/salinity "
    "controls. Compare its initial AMOC components with the saved independent full AMOC adjoint at "
    "this same zero point. Then stream an independent canonical tangent with two complete initial "
    "forcing pairs. Check only terminal heat as a selected-scale gate; intermediate observations are "
    "diagnostics. This does not complete the original coarse initial-heat audit or its optimization.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def check(name, passed, **detail):
    report["checks"].append(dict(name=name, passed=bool(passed), detail=detail))
    save()
    assert passed, (name, detail)


def snapshot(label, carry, parameters):
    path = directory / f"{label}.npz"
    assert not path.exists()
    arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
    arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
    arrays.update({"parameter_" + name: np.asarray(value) for name, value in parameters.items() if value is not None})
    np.savez_compressed(path, **arrays)
    report["snapshots"].append(dict(label=label, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    save()


save()
try:
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    reference = previous["initial_snapshot"]
    path = Path(reference["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == reference["sha256"]
    with np.load(path) as archive:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )
    response = Response(ocean, tuple(report["control_indices"]), config)
    provider = response.finite_provider()
    point = jnp.zeros(2, dtype=jnp.float64)
    initial, parameters = provider.controls(point, 0, 0)
    original_status = ocean.prepared.check_status
    original_observe = provider.observe
    counter = [0]

    def checked(carry):
        original_status(carry)
        if not isinstance(carry.failure_code, jax.core.Tracer):
            counter[0] += 1
            if counter[0] % 360 == 0:
                report["jacobian_step"] = counter[0]
                save()
                print(json.dumps(dict(phase=report["phase"], step=counter[0])), flush=True)

    def observed(carry):
        value = original_observe(carry)
        if not isinstance(carry.failure_code, jax.core.Tracer):
            day = round((float(carry.variables.time) - float(ocean.initial.variables.time)) / ocean.dt)
            if day in (1200, 2400, 3600):
                report["canonical_records"].append(
                    dict(step=day, heat=float(value[ocean.heat_index]), amoc=float(value[ocean.amoc_index]))
                )
                snapshot(f"base-{day}", carry, parameters)
        return value

    ocean.prepared.check_status = checked
    provider.observe = observed
    jacobian_started = time.perf_counter()
    try:
        values, columns = provider.jacobian(point)
        jax.block_until_ready(columns)
    finally:
        ocean.prepared.check_status = original_status
        provider.observe = original_observe
    report["jacobian_seconds"] = time.perf_counter() - jacobian_started
    path = directory / "observation-jacobian.npz"
    np.savez_compressed(path, values=np.asarray(values), jacobian=np.asarray(columns))
    report["observation_jacobian"] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    report.update(
        negative_heat_initial_gradient=np.asarray(-columns[:, -1, ocean.heat_index]).tolist(),
        negative_amoc_initial_gradient=np.asarray(-columns[:, -1, ocean.amoc_index]).tolist(),
    )
    check("finite complete observation Jacobian", np.isfinite(columns).all(), shape=list(columns.shape))
    check(
        "every initial AMOC component agrees with independent checkpoint",
        np.allclose(
            report["negative_amoc_initial_gradient"], reverse["full_control_gradient"][:2], rtol=1e-5, atol=1e-9
        ),
        forward=report["negative_amoc_initial_gradient"],
        reverse=reverse["full_control_gradient"][:2],
    )
    for boundary, old in enumerate(previous["measurements"]):
        for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
            check(
                "canonical observation",
                np.isclose(values[boundary, index], old[name + "_value"], rtol=1e-12, atol=1e-12),
                step=old["step"],
                observation=name,
            )
    for step in (1200, 2400, 3600):
        current_ref = next(ref for ref in report["snapshots"] if ref["label"] == f"base-{step}")
        old_ref = next(ref for ref in previous["state_snapshots"] if ref["label"] == f"state-{step}-base")
        assert hashlib.sha256(Path(old_ref["path"]).read_bytes()).hexdigest() == old_ref["sha256"]
        with np.load(current_ref["path"]) as current, np.load(old_ref["path"]) as old:
            changed = [name for name in initial.variables.fields() if not np.array_equal(current[name], old[name])]
        check("initial-family canonical every-field parity", not changed, step=step, changed=changed)
    initial_direction = jnp.arange(1, 3, dtype=point.dtype)
    initial_direction /= jnp.linalg.norm(initial_direction)
    products = {
        name: np.asarray(jnp.einsum("k,kb->b", initial_direction, columns[:2, :, index])).tolist()
        for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index))
    }
    report["initial_direction"] = np.asarray(initial_direction).tolist()
    report["initial_directional_products"] = products
    del columns
    provider.activate("tangent")
    report["phase"] = "independent_initial_tangent_and_complete_pairs"
    save()
    direction = initial_direction
    (_, parameters), (tangent, dp) = jax.jvp(lambda z: provider.controls(z, 0, 0), (point,), (direction,))
    base, parameters = provider.controls(point, 0, 0)
    pairs = []
    for epsilon in (3e-8, 1e-8):
        plus, pp = provider.controls(point + epsilon * direction, 0, 0)
        minus, pm = provider.controls(point - epsilon * direction, 0, 0)
        pairs.append((epsilon, plus, pp, minus, pm))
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
            snapshot(f"failure-{step}-base", base, parameters)
            for epsilon, plus, pp, minus, pm in pairs:
                snapshot(f"failure-{step}-plus-{epsilon}", plus, pp)
                snapshot(f"failure-{step}-minus-{epsilon}", minus, pm)
                original_status(plus)
                original_status(minus)
            original_status(base)
        if step % 360 == 0:
            report["forward_step"] = step
            save()
            print(json.dumps(dict(phase=report["phase"], step=step)), flush=True)
        if step not in (1200, 2400, 3600):
            continue
        boundary = step // 1200 - 1
        observation, product = jax.jvp(ocean.observe, (base,), (tangent,))
        for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
            check(
                "grouped and independent initial tangent",
                np.isclose(product[index], products[name][boundary], rtol=1e-5, atol=1e-9),
                step=step,
                observation=name,
                grouped=products[name][boundary],
                streamed=float(product[index]),
            )
        snapshot(f"independent-base-{step}", base, parameters)
        path = directory / f"initial-tangent-{step}.npz"
        np.savez_compressed(
            path, **{name: np.asarray(v) for name, v in tangent.variables.items() if v.dtype != jax.dtypes.float0}
        )
        report.setdefault("tangent_snapshots", []).append(
            dict(step=step, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        )
        for epsilon, plus, pp, minus, pm in pairs:
            pv, mv = ocean.observe(plus), ocean.observe(minus)
            row = dict(step=step, epsilon=epsilon)
            for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
                fd = float((pv[index] - mv[index]) / (2 * epsilon))
                row.update(
                    {
                        name: fd,
                        name + "_plus": float(pv[index]),
                        name + "_minus": float(mv[index]),
                        name + "_passed": bool(np.isclose(fd, products[name][boundary], rtol=2e-3, atol=1e-8)),
                    }
                )
            report["initial_pair_records"].append(row)
            snapshot(f"initial-{step}-plus-{epsilon}", plus, pp)
            snapshot(f"initial-{step}-minus-{epsilon}", minus, pm)
    terminal = [row for row in report["initial_pair_records"] if row["step"] == 3600]
    passed = sum(row["heat_passed"] for row in terminal) >= 2
    report["checks"].append(
        dict(
            name="initial heat selected-scale plateau",
            passed=passed,
            detail=dict(matches=sum(row["heat_passed"] for row in terminal)),
        )
    )
    report.update(status="passed" if passed else "stopped_derivative_gate", phase="complete")
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
