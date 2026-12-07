"""Check the accepted finite heat-update point before another optimizer gradient."""

from pathlib import Path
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
trial_path = root / "positive-tke-diffusion-finite-updates/result.json"
trial = json.loads(trial_path.read_text())
assert trial["status"] == "measured"
accepted = next(row for row in trial["measurements"] if row["epsilon"] == 1.0)
assert accepted["improves"] and all(row["passed"] for row in accepted["checks"])
directory = root / "public-tke-perturbed-control-probe"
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
config = dict(
    setup="global_4deg",
    physics="default",
    mode="study",
    steps=3600,
    spinup_steps=0,
    neutral_policy="nonstable",
    tke_policy="positive_diffusion",
    ram_checkpoints=64,
    disk_checkpoints=0,
    device="gpu",
)
report = dict(
    status="running",
    config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    trial_parent=dict(path=str(trial_path), sha256=hashlib.sha256(trial_path.read_bytes()).hexdigest()),
    initial_snapshot=initial_ref,
    provenance=collect(config, source_directory=directory / "sources"),
    control_point=trial["direction"],
    measurements=[],
    state_snapshots=[],
    retained_epsilons=[1e-7, 3e-8],
    completed_case=False,
    optimization_run=False,
    scope="Public ten-year directional tangent and two complete forcing pairs at the unit-norm heat-improving point. Reuse the exactly verified public prepared state. Check daily native status and both heat/overturning gates every 120 days with unchanged two-match rtol=2e-3/atol=1e-8 criteria. Retain complete current and prior passing carries on failure before any additional expensive optimizer gradient.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def snapshots(step, items, key, prefix):
    report.setdefault(key, [])
    for label, carry, parameters, derivative in items:
        path = directory / f"{prefix}-{step}-{label}.npz"
        assert not path.exists()
        arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
        arrays.update(failure_code=np.asarray(carry.failure_code), failed_iteration=np.asarray(carry.failed_iteration))
        arrays.update(
            {"parameter_" + name: np.asarray(value) for name, value in parameters.items() if value is not None}
        )
        if derivative is not None:
            arrays.update(
                {
                    "tangent_" + name: np.asarray(value)
                    for name, value in derivative.variables.items()
                    if value.dtype != jax.dtypes.float0
                }
            )
        np.savez_compressed(path, **arrays)
        report[key].append(
            dict(step=step, case=label, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        )


def current_items():
    items = [("base", base, parameters, tangent)]
    for index, (_, plus, pp, minus, pm) in enumerate(pairs):
        items.extend(((f"plus-{index}", plus, pp, None), (f"minus-{index}", minus, pm, None)))
    return items


save()
try:
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    expected_settings = dict(annual["cases"][1]["config"])
    assert ocean.sim.state.settings.enable_tke_positive_diffusion
    path = Path(initial_ref["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == initial_ref["sha256"]
    with np.load(path) as archive:
        ocean.initial = ocean.prepared.replace_variables(
            ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()}
        )
    provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
    provider.activate("tangent")
    point = jnp.asarray(trial["direction"])
    direction = jnp.arange(1, 5, dtype=point.dtype)
    direction /= jnp.linalg.norm(direction)
    (_, parameters), (tangent, dp) = jax.jvp(lambda z: provider.controls(z, 0, 0), (point,), (direction,))
    base, parameters = provider.controls(point, 0, 0)
    pairs = []
    for epsilon in report["retained_epsilons"]:
        plus, pp = provider.controls(point + epsilon * direction, 0, 0)
        minus, pm = provider.controls(point - epsilon * direction, 0, 0)
        pairs.append((epsilon, plus, pp, minus, pm))
    report.update(direction=np.asarray(direction).tolist(), response_settings=dict(ocean.sim.state.settings.items()))
    previous = (0, current_items())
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
        codes = np.asarray(jnp.stack([carry.failure_code for _, carry, _, _ in current_items()]))
        if np.any(codes):
            report.update(native_failure_step=step, native_failure_codes=codes.tolist())
            snapshots(step, current_items(), "state_snapshots", "state")
            save()
            ocean.prepared.check_status(current_items()[int(np.flatnonzero(codes)[0])][1])
        if step % 120:
            continue
        value, product = jax.jvp(ocean.observe, (base,), (tangent,))
        row = dict(step=step, finite_differences=[])
        for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
            row[name + "_value"] = float(value[index])
            row[name + "_jvp"] = float(product[index])
        if step in (1200, 2400, 3600):
            old = next(item for item in accepted["observations"] if item["step"] == step)
            row["native_trial_value_agreement"] = {
                name: bool(np.isclose(row[name + "_value"], old[name], rtol=1e-12, atol=1e-12))
                for name in ("heat", "amoc")
            }
        for epsilon, plus, pp, minus, pm in pairs:
            pv, mv = ocean.observe(plus), ocean.observe(minus)
            fd = (pv - mv) / (2 * epsilon)
            sample = dict(epsilon=epsilon, fields={})
            for name, index in (("heat", ocean.heat_index), ("amoc", ocean.amoc_index)):
                sample[name] = float(fd[index])
                sample[name + "_plus"] = float(pv[index])
                sample[name + "_minus"] = float(mv[index])
                sample[name + "_passed"] = bool(np.isclose(fd[index], product[index], rtol=2e-3, atol=1e-8))
            for name, mask in (("temp", "maskT"), ("salt", "maskT"), ("tke", "maskW"), ("eke", "maskW")):
                wet = np.asarray(getattr(base.variables, mask)[2:-2, 2:-2]) > 0
                ad = np.asarray(getattr(tangent.variables, name)[2:-2, 2:-2, :, base.variables.tau])
                secant = np.asarray(
                    (
                        getattr(plus.variables, name)[2:-2, 2:-2, :, plus.variables.tau]
                        - getattr(minus.variables, name)[2:-2, 2:-2, :, minus.variables.tau]
                    )
                    / (2 * epsilon)
                )
                sample["fields"][name] = dict(
                    tangent_norm=float(np.linalg.norm(ad[wet])),
                    secant_norm=float(np.linalg.norm(secant[wet])),
                    relative_error=float(np.linalg.norm((secant - ad)[wet]) / max(np.linalg.norm(ad[wet]), 1e-30)),
                )
            row["finite_differences"].append(sample)
        row["matches"] = {
            name: sum(sample[name + "_passed"] for sample in row["finite_differences"]) for name in ("heat", "amoc")
        }
        report["measurements"].append(row)
        save()
        print(json.dumps(dict(step=step, matches=row["matches"])), flush=True)
        failed = min(row["matches"].values()) < 2
        if failed or step in (1200, 2400, 3600):
            snapshots(step, current_items(), "state_snapshots", "state")
            save()
        if failed:
            snapshots(previous[0], previous[1], "prior_pass_snapshots", "prior")
            report.update(status="stopped_derivative_gate", stop_day=step)
            break
        previous = (step, current_items())
    else:
        report["status"] = "completed"
    save()
except Exception:
    error = traceback.format_exc()
    try:
        if "previous" in locals() and not report.get("prior_pass_snapshots"):
            snapshots(previous[0], previous[1], "prior_pass_snapshots", "prior")
        if "pairs" in locals() and not any(r["step"] == locals().get("step", 0) for r in report["state_snapshots"]):
            snapshots(locals().get("step", 0), current_items(), "state_snapshots", "exception")
    except Exception:
        report["checkpoint_error"] = traceback.format_exc()
    report.update(status="error", error=error)
    save()
    raise
