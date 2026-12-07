"""Test an independent derivative of first-step forced mixing against native work."""

import ast
from decimal import Decimal, localcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter
import traceback

import numpy as np

os.environ["JAX_PLATFORMS"] = "cpu"
B = Path(__file__).resolve().parent
STEM = "eos5-embedded-first-forced-tangent-v1"
SP = B / f"{STEM}-specification.json"
OUT = B / f"{STEM}-cpu"
OUT.mkdir()
L = np.longdouble
begin = perf_counter()
report = dict(status="running", stage="inputs", checks=[], physical_roots=0, full_coupled_products=0)


def reference(path):
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def checked(item):
    p = Path(item["path"])
    assert item == reference(p), p
    return p


def load(item):
    return json.loads(checked(item).read_text())


def arrays(item):
    with np.load(checked(item), allow_pickle=False) as saved:
        return dict(saved)


def save():
    report["seconds"] = perf_counter() - begin
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(value, name):
    report["checks"].append(dict(name=name, passed=bool(value)))
    save()
    assert value, name


def replay_opening(baseline, namespace):
    producer = checked(baseline["producer"])
    code = ast.parse(producer.read_text(), str(producer))
    required = {"initial_state", "map_resolved_work"}
    functions = [node for node in code.body if isinstance(node, ast.FunctionDef) and node.name in required]
    assert {node.name for node in functions} == required
    trial = next(node for node in code.body if isinstance(node, ast.Try))
    stop = next(
        i for i, node in enumerate(trial.body)
        if ast.unparse(node) == "report['stage'] = 'full prospective forced pair'"
    )
    exec(compile(ast.Module(body=functions + trial.body[:stop], type_ignores=[]), str(producer), "exec"), namespace)
    return (namespace[name] for name in ("measured_columns", "faces", "settings", "dt", "tr", "solve_prospective"))


def work_conditions(slope, work, arithmetic):
    maximum, minimum, subtract = (arithmetic[name] for name in ("maximum", "minimum", "subtract"))
    remainders = {}
    evaluation = {}
    baseline = work[Decimal(0)]
    epsilon = Decimal.from_float(np.finfo(float).eps)
    floor = 500 * epsilon * maximum(baseline)
    for radius in ("0.001", "0.0003"):
        h = Decimal(radius)
        finite = tuple(v / (2 * h) for v in subtract(work[h], work[-h]))
        error = maximum(subtract(finite, (slope, slope)))
        evaluation[f"centered {radius}"] = error <= Decimal("1e-8") + Decimal(".002") * abs(slope)
        for delta in (h, -h):
            effect = subtract(work[delta], baseline)
            remainder = subtract(effect, (delta * slope, delta * slope))
            remainders[delta] = remainder
            evaluation[f"resolved and useful {delta}"] = (
                minimum(remainder) > floor and maximum(remainder) <= Decimal(".1") * minimum(effect)
            )
    lower_order = {}
    for sign in (1, -1):
        lower = minimum(remainders[sign * Decimal(".001")])
        upper = maximum(remainders[sign * Decimal(".0003")])
        order = (lower / upper).ln() / (Decimal(".001") / Decimal(".0003")).ln() if lower > 0 else None
        lower_order[str(sign)] = str(order) if order is not None else None
        evaluation[f"Taylor {sign}"] = order is not None and order >= Decimal("1.8")
    return dict(accepted=all(evaluation.values()), checks=evaluation, Taylor_order_lower_bound=lower_order)


try:
    definition = json.loads(SP.read_text())
    checked(definition["producer"])
    baseline = load(definition["zero_pair"])
    assert baseline["signed_first_prospective_pair_verified"] and baseline["control"] == 0
    zero_spec = load(baseline["specification"])
    signed = load(definition["signed_observations"])
    donor = load(definition["eddy_direction"])
    check(signed["verified"] and signed["aligned_native_control_cases"] == 5
          and donor["first_local_eddy_supply_direction_verified"], "matching signed work and independent donor change")
    check(signed["work_pair_results"]["0"]["first"] == definition["zero_pair"], "accepted zero-control first step")
    scope = dict(globals(), SPEC=zero_spec)
    columns, faces, settings, dt, tr, solve = replay_opening(zero_spec, scope)

    # Load the trial tangent alongside the unchanged forward implementation.
    module = importlib.util.spec_from_file_location("prepared_pair_eddy_tangent", checked(definition["candidate"]))
    tangent_module = importlib.util.module_from_spec(module)
    sys.modules[module.name] = tangent_module
    module.loader.exec_module(tangent_module)
    import jax
    from dataclasses import replace

    report["stage"] = "replay verified zero-control roots"
    save()
    step = solve(columns, faces, settings, dt, tr)
    report["physical_roots"] = sum(map(len, step["leads"])) + len(step["forecast"]) + len(step["corrected"])
    check(report["physical_roots"] == definition["budget"]["physical_roots"], "one accepted ten-root advance")
    sides = ("west", "east")
    for side, root in zip(sides, step["corrected"], strict=True):
        for name, member in (("inputs", "input"), ("output", "state"), ("event", "trace")):
            old = arrays(baseline[f"{side}_{member}"])
            check(old.keys() == root[name].keys() and all(np.array_equal(old[k], v) for k, v in root[name].items()),
                  f"same independently checked {side} {name}")
    # Check that the independently computed stock change describes the
    # compensated transported stock used by this first vertical opening.
    prior = {}
    for beta, record in load(donor["specification"])["eddy_runs"].items():
        observed = load(record)
        data = arrays(observed["boundaries"])
        prior[beta] = (data["eddy_stock_comparison_paired"].astype(L)
                       + data["eddy_stock_comparison_paired_low"].astype(L)
                       + L(dt) * data["eddy_stock_comparison_active_rate"].astype(L))
    independent_eddy = []
    fixed = []
    for i, (side, column) in enumerate(zip(sides, columns, strict=True)):
        local = donor["direction"][side]
        rate = np.asarray(local["paired_eddy_loss_rate_direction"])
        stock = np.asarray(local["implicit_eddy_stock_direction"]) + dt * rate
        for radius in ("0.001", "0.0003"):
            wet = slice(local["first_wet_index"], None)
            observed = (prior[radius][i, wet] - prior["-" + radius][i, wet]) / (2 * L(radius))
            check(np.max(abs(observed - stock)) <= L(".002") * np.max(abs(observed)),
                  f"reconstructed first {side} donor stock at {radius}")
        direction = tangent_module.ColumnDirection(
            np.zeros_like(column.high), np.zeros_like(column.low),
            column.energy if i == 0 else np.zeros_like(column.energy),
            np.zeros_like(column.stratification), np.zeros_like(column.preceding_shear),
        )
        fixed.append(direction)
        independent_eddy.append(replace(direction, eddy_energy=stock, eddy_loss_rate=rate))

    arithmetic = runpy.run_path(str(checked(definition["interval_arithmetic"])))
    archive = {}
    for beta, phases in signed["work_pair_results"].items():
        pair = load(phases["first"])
        check(pair["status"] == "verified", f"independently verified work for {beta}")
        archive[Decimal(beta)] = {c["side"]: c["audit"]["work_J"] for c in pair["columns"]}
    report["first_work_checks"] = {}
    for mode, directions in (("varying_donor", independent_eddy), ("fixed_donor", fixed)):
        report["stage"] = mode
        save()
        jax.clear_caches()
        product = tangent_module.solve_prospective_tangent(
            columns, faces, settings, dt, tr, step,
            column=directions, velocity=tuple(np.zeros_like(face.velocity) for face in faces),
        )
        report["full_coupled_products"] += 1
        checked_work = {}
        with localcontext() as context:
            context.prec = 80
            for side, tangent in zip(sides, product["corrected"], strict=True):
                work = {beta: arithmetic["work_bounds"]([result[side]])[1] for beta, result in archive.items()}
                slope = Decimal.from_float(float(tangent["work"]))
                checked_work[side] = dict(slope_J=str(slope), **work_conditions(slope, work, arithmetic))
        report["first_work_checks"][mode] = checked_work
        if mode == "varying_donor":
            carry = {}
            for side, direction in zip(sides, product["columns"], strict=True):
                for name in ("high", "low", "energy", "stratification", "preceding_shear", "eddy_energy", "eddy_loss_rate"):
                    carry[f"{side}_{name}"] = getattr(direction, name)
            for face, velocity in enumerate(product["velocity"]):
                carry[f"velocity_{face}"] = velocity
            path = OUT / "first-corrected-direction.npz"
            np.savez_compressed(path, **carry)
            report["first_corrected_direction"] = reference(path)
        save()
    check(report["full_coupled_products"] == definition["budget"]["full_coupled_products"],
          "one independent derivative and one fixed-donor comparison")
    report.update(
        status="verified",
        stage="complete",
        first_embedded_mixing_tangent_accepted=all(
            row["accepted"] for row in report["first_work_checks"]["varying_donor"].values()
        ),
        two_step_mixing_tangent_accepted=False,
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(specification=reference(SP), producer=reference(__file__))
    save()
print(json.dumps({key: report.get(key) for key in (
    "status", "stage", "error", "first_embedded_mixing_tangent_accepted", "first_work_checks"
)}), flush=True)
if report["status"] != "verified":
    raise SystemExit(1)
