"""Differentiate the second native tracer opening and test enthalpy storage errors."""

import ast
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-embedded-second-tracer-opening-direction-v2"
SP = B / f"{STEM}-specification.json"
OUT = B / f"{STEM}-cpu"
OUT.mkdir()
L = np.longdouble
EPS = L(np.finfo(float).eps)
started = perf_counter()
report = dict(status="running", stage="admission", checks=[], native_steps=0, tracer_products=0)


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


def call_setup(record, definition):
    source = checked(record)
    code = ast.parse(source.read_text(), str(source))
    function = next(node for node in code.body if isinstance(node, ast.FunctionDef) and node.name == "open_setup")
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), globals())
    return open_setup(definition)


def reconstructed_enthalpy(original, tau, spec, reference_functions):
    eos = reference_functions(checked(spec["equation_of_state"]).read_text(), np)
    for name in eos:
        if name == "rho0" or (name.startswith("v") and name[1:].isdigit()):
            eos[name] = L(eos[name])
    temperature, salinity = (original[name][..., tau].astype(L) for name in ("temp", "salt"))
    pressure = abs(original["zt"]).astype(L)
    enthalpy = eos["gsw_dyn_enthalpy"](salinity, temperature, pressure) * original["maskT"]
    derivative = -L(1024) / L(9.81) * eos["gsw_dHdT"](salinity, temperature, pressure)
    result = {}
    for name, value in (("Hd", enthalpy), ("int_drhodT", derivative)):
        stored = original[name].copy()
        stored[..., tau] = value
        result[name] = stored
    return result


def compare_tracer_and_work(definition, scope, opening, slope, updated_base, updated_direction):
    saved = scope["saved"]
    settings = scope["settings"]
    pair = scope["pair"]
    exact, mp = (scope[name] for name in ("exact", "mp"))
    energy, eos = scope["finite_energy"], scope["eos"]
    taup1 = int(saved["taup1"])
    widths = saved["dzw"].astype(L).copy()
    widths[-1] /= 2
    rho = L(settings["rho_0"])
    momentum_dt = L(settings["dt_mom"])
    zero = arrays(load(definition["zero_second_opening"])["next_opening"])
    original = {}
    for beta, files in definition["signed_observations"].items():
        next_record = load(files["opening"])
        source = load(files["sources"])
        check(next_record["next_opening_transport_verified"] and source["compensated_second_signed_eddy_verified"],
              f"verified second tracer and energy sources at {beta}")
        original[beta] = (arrays(next_record["next_opening"]), arrays(source["boundaries"]))

    comparisons = {}
    for i, (x, y) in enumerate(pair):
        wet_w = saved["maskW"][x, y]
        wet_t = saved["maskT"][x, y]
        area = L(saved["area_t"][x, y])
        thickness = saved["dzt"][wet_t]
        pressure = abs(saved["zt"][wet_t])
        volume = rho * area * widths[wet_w] * momentum_dt
        base = [
            [exact(a) + exact(b) for a, b in zip(zero["prevertical_high"][j, x, y, wet_t],
                                                 zero["prevertical_low"][j, x, y, wet_t], strict=True)]
            for j in range(2)
        ]

        def work(change):
            endpoint = [[a + b for a, b in zip(row, increment, strict=True)]
                        for row, increment in zip(base, change, strict=True)]
            return energy(*base, *endpoint, pressure, thickness, exact(rho), exact(area), eos)

        native = original["0"][1]["TKE_open_P_diss_adv"][i, wet_w].astype(L)
        baseline = opening["P_diss_adv"][x, y, wet_w].astype(L)
        reconstructed = updated_base["P_diss_adv"][x, y, wet_w].astype(L)
        check(abs(np.dot(volume, baseline - native)) <= L(".01"), f"original zero advective work {(x, y)}")
        base_difference = np.dot(volume, reconstructed - baseline)
        shift = slope["P_diss_adv"][x, y, wet_w].astype(L)
        revised_shift = updated_direction["P_diss_adv"][x, y, wet_w].astype(L)
        cells = {}
        for radius in ("0.001", "0.0003"):
            h = L(radius)
            plus, minus = (original[key] for key in (radius, "-" + radius))
            delta = []
            for j in range(2):
                change = [
                    (sum(exact(plus[0][part][j, x, y, k]) - exact(minus[0][part][j, x, y, k])
                         for part in ("prevertical_high", "prevertical_low"))) / 2
                    for k in np.flatnonzero(wet_t)
                ]
                delta.append(change)
            calculated = [
                [mp.mpf(radius) * exact(value) for value in slope[name][x, y, wet_t, taup1]]
                for name in ("temp", "salt")
            ]
            observed_work = work(delta)
            tracer_error = abs(work(calculated) - observed_work)
            tracer_limit = mp.mpf(".01") + mp.mpf(".002") * abs(observed_work)
            tracer_passed = tracer_error <= tracer_limit
            tracer_roundoff_by_component = [
                max(abs(a - b) / exact(abs(np.spacing(value))) for a, b, value in zip(
                    calc, obs, zero["prevertical_high"][j, x, y, wet_t], strict=True
                ))
                for j, (calc, obs) in enumerate(zip(calculated, delta, strict=True))
            ]
            advected = (plus[1]["TKE_open_P_diss_adv"][i, wet_w].astype(L)
                        - minus[1]["TKE_open_P_diss_adv"][i, wet_w].astype(L)) / 2
            expected_work = np.dot(volume, advected)
            work_error = np.dot(volume, h * shift - advected)
            advective_passed = abs(work_error) <= L(".01") + L(".002") * abs(expected_work)
            cells[radius] = dict(
                tracer_pressure_work_J=float(observed_work),
                tracer_pressure_error_J=float(tracer_error),
                tracer_limit_J=float(tracer_limit),
                original_tracer_check_passed=bool(tracer_passed),
                observed_minus_predicted_normalized_by_local_spacing=list(map(float, tracer_roundoff_by_component)),
                original_advective_check_passed=bool(advective_passed),
                advective_energy_work_J=float(expected_work),
                advective_energy_error_J=float(work_error),
                enthalpy_baseline_effect_on_signed_advective_work_J=float(np.dot(volume, h * (revised_shift - shift))),
            )
        comparisons[str((x, y))] = dict(
            enthalpy_storage_effect_on_zero_advective_work_J=float(base_difference),
            scales=cells,
        )
    return comparisons


try:
    definition = json.loads(SP.read_text())
    checked(definition["producer"])
    native_motion = load(definition["second_momentum"])
    check(native_motion["status"] == "verified" and native_motion["second_momentum_and_surface_directions_verified"],
          "independently verified second momentum and surface directions")
    scope, baseline = call_setup(definition["opening_setup_producer"], definition)
    jax, jnp = (scope[key] for key in ("jax", "jnp"))
    from eos5_column_reference_v2 import functions

    motion = arrays(native_motion["directions"])
    first = arrays(load(definition["first_prognostic_seed"])["directions"])
    thermo = arrays(load(definition["first_thermodynamic_seed"])["directions"])
    original = arrays(baseline["native_prethermodynamic_state"])
    tau = int(original["tau"])
    taup1 = int(original["taup1"])
    first_fields = {"temp": first["temp"], "salt": first["salt"], "tke": first["tke"], "w": first["w"],
                    "int_drhodT": thermo["int_drhodT"], "int_drhodS": thermo["int_drhodS"], "prho": thermo["prho"]}
    for name in ("rho", "Nsqr", "Hd"):
        first_fields[name] = thermo[name] + thermo[f"{name}_low"]
    for name, value in first_fields.items():
        if name == "prho":
            motion[name] = value
            continue
        motion[name] = np.zeros_like(original[name])
        motion[name][..., tau] = value
    shapes = {key: np.shape(original[key]) for key in motion}
    check(all(np.shape(value) == shapes[key] for key, value in motion.items()), "full native input direction shapes")
    changes = {name: jnp.asarray(value) for name, value in motion.items()}
    ocean = scope["ocean"]
    original_values = ocean.prepared.replace_variables(
        ocean.initial, **{key: jnp.asarray(value) for key, value in original.items()}
    ).variables
    repaired = reconstructed_enthalpy(original, tau, definition, functions)
    modified_values = ocean.prepared.replace_variables(
        ocean.initial, **{key: jnp.asarray(repaired.get(key, value)) for key, value in original.items()}
    ).variables
    fields = ("temp", "salt", "dtemp", "dsalt", "dHd", "P_diss_adv", "P_diss_hmix", "P_diss_iso", "P_diss_skew")

    def tracer_prefix(alpha, values, directions):
        state = ocean.prepared._make_state(values, scope["parameters"])
        with scope["tracing_context"](), state.variables.unlock():
            state.variables.update({key: getattr(values, key) + alpha * change for key, change in directions.items()})
            out = scope["tracers_to_mixing"](state)
            return {key: getattr(out, key) for key in fields}

    @jax.jit
    def derive(values, directions):
        dtype = values.temp.dtype
        return jax.jvp(lambda alpha: tracer_prefix(alpha, values, directions),
                       (jnp.zeros((), dtype=dtype),), (jnp.ones((), dtype=dtype),))

    jax.clear_caches()
    report["stage"] = "original native tracer product"
    save()
    primal, slopes = jax.device_get(derive(original_values, changes))
    report["tracer_products"] += 1
    report["stage"] = "same product with independently reconstructed absolute diagnostic values"
    save()
    updated, shifted_slopes = jax.device_get(derive(modified_values, changes))
    report["tracer_products"] += 1
    target = arrays(baseline["next_opening"])["prevertical_high"]
    for i, name in enumerate(("temp", "salt")):
        scale = max(np.max(abs(target[i])), np.finfo(float).tiny)
        check(np.max(abs(primal[name][..., taup1] - target[i])) <= 500 * EPS * scale,
              f"original second prevertical {name}")
        check(np.array_equal(primal[name], updated[name]) and np.array_equal(slopes[name], shifted_slopes[name]),
              f"absolute enthalpy storage leaves tracer {name} and its derivative unchanged")
    check(all(np.isfinite(value).all() for value in slopes.values()), "finite native tracer and energy directions")
    path = OUT / "second-tracer-and-energy-directions.npz"
    np.savez_compressed(path, **slopes)
    report["directions"] = ref(path)
    path = OUT / "advective-enthalpy-baselines-and-directions.npz"
    np.savez_compressed(path,
                        original_baseline=primal["P_diss_adv"], reconstructed_baseline=updated["P_diss_adv"],
                        original_slope=slopes["P_diss_adv"], reconstructed_slope=shifted_slopes["P_diss_adv"])
    report["enthalpy_reconstruction_comparison"] = ref(path)
    report["stage"] = "original signed tracer and enthalpy work contractions"
    save()
    comparisons = compare_tracer_and_work(definition, scope, primal, slopes, updated, shifted_slopes)
    nominal_error = max(abs(row["enthalpy_storage_effect_on_zero_advective_work_J"]) for row in comparisons.values())
    directional_error = max(abs(value["enthalpy_baseline_effect_on_signed_advective_work_J"])
                            for row in comparisons.values() for value in row["scales"].values())
    rows = [row for col in comparisons.values() for row in col["scales"].values()]
    tracer_passed = all(row["original_tracer_check_passed"] for row in rows)
    advective_passed = all(row["original_advective_check_passed"] for row in rows)
    report.update(
        status="verified", stage="complete diagnostic with original gates reported",
        second_tracer_pressure_direction_verified=tracer_passed,
        second_advective_work_direction_verified=advective_passed,
        second_tracer_and_advective_work_direction_verified=tracer_passed and advective_passed,
        enthalpy_absolute_storage_immaterial_to_zero_advective_work=nominal_error <= .01,
        enthalpy_absolute_storage_immaterial_to_advective_direction=directional_error <= .01,
        complete_second_opening_verified=False, two_step_mixing_tangent_accepted=False,
        comparisons=comparisons,
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(specification=ref(SP), producer=ref(__file__))
    save()
print(json.dumps({key: report.get(key) for key in ("status", "stage", "error", "comparisons")}), flush=True)
if report["status"] != "verified":
    raise SystemExit(1)
