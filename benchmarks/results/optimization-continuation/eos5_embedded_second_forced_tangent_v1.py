"""Test independently differentiated mixing work over two evolved Veros steps."""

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
STEM = "eos5-embedded-second-forced-tangent-v1"
SP = B / f"{STEM}-specification.json"
OUT = B / f"{STEM}-cpu"
OUT.mkdir()
L = np.longdouble
started = perf_counter()
report = dict(status="running", stage="admission", checks=[], native_steps=0, physical_roots=0, products=0)


def ref(path):
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=str(path), sha256=digest)


def checked(item):
    path = Path(item["path"])
    assert item == ref(path), path
    return path


def load(item):
    return json.loads(checked(item).read_text())


def arrays(item):
    with np.load(checked(item), allow_pickle=False) as saved:
        return dict(saved)


def save():
    report["seconds"] = perf_counter() - started
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(value, name):
    report["checks"].append(dict(name=name, passed=bool(value)))
    save()
    assert value, name


def original_second_opening(definition):
    specification = load(definition["replayed_second_pair_specification"])
    path = checked(specification["producer"])
    code = ast.parse(path.read_text(), str(path))
    trial = next(node for node in code.body if isinstance(node, ast.Try))
    stop = next(i for i, node in enumerate(trial.body)
                if ast.unparse(node) == "report['stage'] = 'full prospective forced pair'")
    setup = [node for node in code.body if isinstance(node, ast.FunctionDef) and node.name == "initial_state"]
    scope = dict(globals(), SPEC=specification)
    exec(compile(ast.Module(body=setup + trial.body[:stop], type_ignores=[]), str(path), "exec"), scope)
    return scope


def column_stability_direction(scope, column, tracer_direction):
    exact, mp, functions = (scope[key] for key in ("exact", "mp", "G"))
    settings = scope["settings"]
    rho = functions["gsw_rho"]
    slope = []
    tracers = [[exact(h) + exact(l) for h, l in zip(high, low, strict=True)]
               for high, low in zip(column.high, column.low, strict=True)]
    pressure = list(map(exact, column.pressure))
    directions = [list(map(exact, value)) for value in tracer_direction]
    for k, depth in enumerate(pressure[:-1]):
        scale = -exact(settings["grav"]) / (exact(settings["rho_0"]) * exact(column.spacing[k]))

        def density(alpha, level):
            t, s = (row[level] + alpha * delta[level] for row, delta in zip(tracers, directions, strict=True))
            return rho(s, t, depth)

        derivative = mp.diff(lambda a: density(a, k + 1) - density(a, k), mp.mpf(0))
        slope.append(float(scale * derivative))
    return np.asarray([*slope, slope[-1]])


def load_work_conditions(item):
    source = checked(item)
    nodes = ast.parse(source.read_text(), str(source)).body
    field = next(node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == "work_conditions")
    namespace = dict(globals())
    exec(compile(ast.Module(body=[field], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["work_conditions"]


try:
    definition = json.loads(SP.read_text())
    checked(definition["producer"])
    baseline = load(definition["accepted_second_pair"])
    check(baseline["status"] == "verified" and baseline["second_common_prospective_pair_verified"],
          "same independent second zero-control work and pressure acceptance")
    opening = load(definition["second_opening"])
    energy = load(definition["second_energy_direction"])
    first_step = load(definition["first_step_direction"])
    signed = load(definition["signed_observations"])
    check(opening["second_tracer_direction_verified_with_independent_saved_tendency_replay"]
          and energy["second_eddy_and_explicit_turbulence_directions_verified"]
          and first_step["first_embedded_mixing_tangent_accepted"]
          and signed["aligned_native_control_cases"] == 5, "independent accepted work directions and signed trajectories")
    check(signed["work_pair_results"]["0"]["second"] == definition["accepted_second_pair"],
          "objective is the original evolving second work")
    scope = original_second_opening(definition)
    columns, faces, settings, dt, tr, solve = (
        scope[name] for name in ("measured_columns", "faces", "settings", "dt", "tr", "solve_prospective")
    )
    order, pair, previous = (scope[name] for name in ("order", "pair", "archive"))
    jax = scope["jax"]
    report["stage"] = "repeat only the accepted zero-control second column roots"
    save()
    step = solve(columns, faces, settings, dt, tr)
    report["physical_roots"] = sum(map(len, step["leads"])) + len(step["forecast"]) + len(step["corrected"])
    check(report["physical_roots"] == definition["budget"]["physical_roots"], "exactly one second prepared solve")
    for side, root in zip(("west", "east"), step["corrected"], strict=True):
        for name, member in (("inputs", "input"), ("output", "state"), ("event", "trace")):
            retained = arrays(baseline[f"{side}_{member}"])
            check(retained.keys() == root[name].keys() and all(np.array_equal(retained[k], v) for k, v in root[name].items()),
                  f"same independently verified second {side} {name}")
    module = importlib.util.spec_from_file_location("prepared_pair_second_tangent", checked(definition["candidate"]))
    product = importlib.util.module_from_spec(module)
    sys.modules[module.name] = product
    module.loader.exec_module(product)
    motion = arrays(opening["direction_archives"]["momentum"])
    tracers = arrays(opening["direction_archives"]["tracer_and_work"])
    sources = arrays(energy["directions"])
    first_direction = arrays(first_step["first_corrected_direction"])
    prognostic = arrays(load(definition["first_prognostic_seed"])["directions"])
    taup1 = int(previous["taup1"])
    column_directions = []
    for side, (x, y), column in zip(("west", "east"), pair, columns, strict=True):
        k = int(previous["kbot"][x, y]) - 1
        tracer = np.stack([tracers[name][x, y, k:, taup1] for name in ("temp", "salt")])
        stratification = column_stability_direction(scope, column, tracer)
        column_directions.append(product.ColumnDirection(
            high=tracer,
            low=np.zeros_like(tracer),
            energy=prognostic["tke"][x, y, k:],
            stratification=stratification,
            preceding_shear=first_direction[f"{side}_preceding_shear"],
            eddy_energy=sources[f"{side}_eddy_energy"],
            eddy_loss_rate=sources[f"{side}_eddy_loss_rate"],
            surface_tracer_flux=np.array([motion[name][x, y] for name in ("forc_temp_surface", "forc_salt_surface")]),
            external_tke_rate=sources[f"{side}_external_tke_rate"],
        ))
    velocity, exterior = [], []
    for face, (axis, x, y) in zip(faces, order, strict=True):
        bottom = len(previous["dzt"]) - len(face.velocity)
        region = slice(bottom, -1)
        owners = ((x, y), (x + 1, y) if axis == "u" else (x, y + 1))
        velocity.append(prognostic[axis][x, y, bottom:])
        exterior.append(sum(
            (motion["kappaM"][a, b, region] / 2 for (a, b), side in zip(owners, face.sides, strict=True)
             if side.column is None),
            start=np.zeros_like(face.spacing),
        ))
    report["stage"] = "differentiate evolved second forced mixing"
    save()
    jax.clear_caches()
    tangent = product.solve_prospective_tangent(
        columns, faces, settings, dt, tr, step, column=column_directions,
        velocity=velocity, exterior_face_viscosity=exterior,
    )
    report["products"] = 1
    carry = {
        f"{side}_{key}": getattr(column, key)
        for side, column in zip(("west", "east"), tangent["columns"], strict=True)
        for key in ("high", "low", "energy", "stratification", "preceding_shear", "eddy_energy")
    }
    carry.update({f"velocity_{i}": v for i, v in enumerate(tangent["velocity"])})
    path = OUT / "second-mixing-directions.npz"
    np.savez_compressed(path, **carry)
    report["directions"] = ref(path)

    report["stage"] = "original second and cumulative work gates"
    save()
    arithmetic = runpy.run_path(str(checked(definition["interval_arithmetic"])))
    evaluate = load_work_conditions(definition["original_work_conditions"])
    earlier = load(first_step["result"])["first_work_checks"]["varying_donor"]
    archive = {}
    for beta, phases in signed["work_pair_results"].items():
        records = [load(phases[name]) for name in ("first", "second")]
        assert all(row["status"] == "verified" for row in records)
        archive[Decimal(beta)] = {
            side: [next(row["audit"]["work_J"] for row in result["columns"] if row["side"] == side)
                   for result in records]
            for side in ("west", "east")
        }
    comparisons = {}
    with localcontext() as context:
        context.prec = 80
        for side, corrected in zip(("west", "east"), tangent["corrected"], strict=True):
            second = Decimal.from_float(float(corrected["work"]))
            initial = Decimal(earlier[side]["slope_J"])
            comparisons[side] = {
                horizon: dict(slope_J=str(slope), **evaluate(slope, {
                    beta: arithmetic["work_bounds"]([values[side][i] for i in steps])[1]
                    for beta, values in archive.items()
                }, arithmetic))
                for horizon, slope, steps in (("second", second, (1,)), ("cumulative", initial + second, (0, 1)))
            }
    passed = all(condition["accepted"] for results in comparisons.values() for condition in results.values())
    report.update(status="verified", stage="complete verified decision", comparisons=comparisons,
                  independently_differentiated_two_step_work_gate_passed=passed,
                  two_step_mixing_tangent_accepted=passed)
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(specification=ref(SP), producer=ref(__file__))
    save()
print(json.dumps({name: report.get(name) for name in ("status", "stage", "error", "comparisons")}), flush=True)
if report["status"] != "verified":
    raise SystemExit(1)
