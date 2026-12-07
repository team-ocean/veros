"""Measure the withheld native tracer opening against the original mixing branch."""

import ast
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback
from types import SimpleNamespace

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-embedded-withheld-native-opening-v1"
SP = B / f"{STEM}-specification.json"
OUT = B / f"{STEM}-cpu"
OUT.mkdir()
started = perf_counter()
L = np.longdouble
report = dict(status="running", stage="admission", checks=[], native_steps=0, openings=0)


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


def save():
    report["seconds"] = perf_counter() - started
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(value, name):
    report["checks"].append(dict(name=name, passed=bool(value)))
    save()
    assert value, name


def setup(definition):
    """Use original settings and kernels with the prespecified archived state."""
    replay = load(definition["reference_opening"])
    assert replay["next_opening_transport_verified"]
    native = load(replay["specification"])
    old = checked(native["producer"])
    tree = ast.parse(old.read_text(), str(old))
    trial = next(node for node in tree.body if isinstance(node, ast.Try))
    stop = next(i for i, node in enumerate(trial.body) if ast.unparse(node).startswith("candidate = "))
    prefix = trial.body[:stop]
    for node in prefix:
        if isinstance(node, ast.Expr) and ast.unparse(node).endswith("'same admitted native archived state')"):
            node.value.args[0] = ast.parse(
                'int(archive["failure_code"]) == 0 and len([r for r in meta["comparisons"] '
                'if r["step"] == SPEC["withheld_step"] and r["production_state"] == SPEC["state"]]) == 1',
                mode="eval",
            ).body
            break
    else:
        raise ValueError("the original archive admission stage changed")
    stage = next(node for node in trial.body if isinstance(node, ast.FunctionDef) and node.name == "stage_prefix")
    scope = dict(globals(), SPEC=dict(native, state=definition["state"], withheld_step=definition["withheld_step"]))
    exec(compile(ast.Module(body=[*prefix, stage], type_ignores=[]), str(old), "exec"), scope)
    return scope, native


def measure(scope, native):
    import ctypes
    import gc
    from veros import VerosSetup
    from veros.routines import tracing_context

    jax, jnp, ocean, archive, params = (scope[key] for key in ("jax", "jnp", "ocean", "archive", "parameters"))
    load_stage = scope["stage_prefix"]
    dynamics = load_stage(checked(native["dynamics_source"]), "_step_dynamics", "thermodynamics",
                          vars(sys.modules[VerosSetup.__module__]), "vs")
    tracer = load_stage(checked(native["thermodynamics_source"]), "thermodynamics", "vmix",
                        vars(scope["thermodynamics"]), "vs")
    variables = ocean.prepared.replace_variables(
        ocean.initial, **{key: jnp.asarray(archive[key]) for key in ocean.initial.variables.fields() if key in archive}
    ).variables
    extract = scope["extract"]

    @jax.jit
    def open_dynamics(start):
        state = ocean.prepared._make_state(start, params)
        with tracing_context(), state.variables.unlock():
            result = dynamics(ocean.sim, state)
            return result, state._solver_residual_ok

    @jax.jit
    def open_tracers(start):
        state = ocean.prepared._make_state(start, params)
        with tracing_context(), state.variables.unlock():
            values = tracer(state)
            return dict(
                temp=extract(values.temp[..., values.taup1]),
                salt=extract(values.salt[..., values.taup1]),
                turbulence=extract(values.tke[..., values.tau]),
                native_mixing_length=extract(values.mxl),
                surface_temperature_flux=extract(values.forc_temp_surface),
                surface_salinity_flux=extract(values.forc_salt_surface),
            )

    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    opened, good = open_dynamics(variables)
    jax.block_until_ready(opened)
    check(good, "original streamfunction residual at the withheld native opening")
    check(int(opened.itt) == int(variables.itt) and float(opened.time) == float(variables.time),
          "no extra step or time advance")
    jax.clear_caches()
    result = jax.device_get(open_tracers(opened))
    check(all(np.all(np.isfinite(value)) for value in result.values()), "finite native withheld opening")
    check(np.array_equal(result["turbulence"], np.stack([
        archive["tke"][x, y, :, int(archive["tau"])] for x, y in scope["pair"]
    ])), "native prevertical prefix retains the original turbulence stock")
    return result


def verify_branch(definition, scope, native, result):
    sys.path.insert(0, native["mpmath_path"])
    import mpmath as mp
    from eos5_column_reference_v2 import exact, functions

    archive, settings = scope["archive"], scope["settings"]
    control_bounds = load(definition["archived_screen"])
    check(control_bounds["verified"] and not control_bounds["archived_state_preflight_passed"],
          "prespecified withheld branch question")
    checked(definition["branch_implementation"])
    data = []
    with mp.workdps(75):
        arithmetic = SimpleNamespace(asarray=lambda x: x, maximum=max, sqrt=mp.sqrt, log=mp.log)
        eos = functions(checked(native["eos"]).read_text(), arithmetic)["gsw_rho"]
        scale = -exact(settings["grav"]) / exact(settings["rho_0"])
        for i, (x, y) in enumerate(scope["pair"]):
            k = int(archive["kbot"][x, y]) - 1
            wet = slice(k, None)
            temperature, salinity, pressure, spacing = (
                list(map(exact, field[wet])) for field in (result["temp"][i], result["salt"][i],
                                                           abs(archive["zt"]), archive["dzw"])
            )
            N = []
            for j, p in enumerate(pressure[:-1]):
                delta = eos(salinity[j + 1], temperature[j + 1], p) - eos(salinity[j], temperature[j], p)
                N.append(float(scale * delta / spacing[j]))
            N = np.asarray([*N, N[-1]])
            energy = result["turbulence"][i, wet]
            shortest_cell = float(np.min(archive["dzt"][wet]))
            conditions = dict(
                positive_turbulence=bool(np.all(energy > 0)),
                stable=bool(np.all(6.6 * N > 1e-11)),
            )
            row = dict(cell=[x, y], minimum_wet_layer_m=shortest_cell,
                       max_native_limited_length_before_transport_m=float(np.max(result["native_mixing_length"][i, wet])),
                       branch_conditions=conditions)
            if all(conditions.values()):
                length = np.sqrt(2.0 * energy / N)
                raw_viscosity = settings["c_k"] * length * np.sqrt(energy)
                conditions.update(
                    above_minimum_length=bool(np.min(length) > settings["mxl_min"]),
                    below_depth_limit=bool(np.max(length) < shortest_cell),
                    uncapped_viscosity=bool(np.max(raw_viscosity) < settings["kappaM_max"]),
                )
                row["maximum_free_mixing_length_m"] = float(np.max(length))
                row["largest_free_length_level"] = int(k + np.argmax(length))
            data.append(row)
    return data


try:
    definition = json.loads(SP.read_text())
    checked(definition["producer"])
    parent = load(definition["rollout"])
    check(parent["original_two_step_rollout_verified"], "same original two-step case")
    scope, native = setup(definition)
    report["stage"] = "one prespecified native prevertical opening"
    save()
    result = measure(scope, native)
    report["openings"] = 1
    snapshot = OUT / "actual-withheld-tracer-opening.npz"
    np.savez_compressed(snapshot, **result)
    report["opening"] = ref(snapshot)
    report["stage"] = "original free-length branch using actual prevertical stratification"
    save()
    fields = verify_branch(definition, scope, native, result)
    admitted = all(all(row["branch_conditions"].values()) for row in fields)
    report.update(status="verified", stage="complete", native_withheld_opening_verified=True,
                  original_mixing_branch_admitted=admitted, transfer_rollout_verified=False, columns=fields)
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(specification=ref(SP), producer=ref(__file__))
    save()
print(json.dumps({k: report.get(k) for k in (
    "status", "stage", "error", "original_mixing_branch_admitted", "columns"
)}), flush=True)
if report["status"] != "verified":
    raise SystemExit(1)
