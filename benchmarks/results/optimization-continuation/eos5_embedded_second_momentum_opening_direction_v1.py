"""Differentiate native momentum and surface restoring at the second opening."""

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
STEM = "eos5-embedded-second-momentum-opening-direction-v1"
SP = B / f"{STEM}-specification.json"
OUT = B / f"{STEM}-cpu"
OUT.mkdir()
L = np.longdouble
EPS = L(np.finfo(float).eps)
started = perf_counter()
report = dict(status="running", stage="admission", checks=[], native_steps=0, prefix_products=0)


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


def open_setup(definition):
    """Reuse the accepted setup without evaluating another full opening."""
    baseline = load(definition["zero_second_opening"])
    assert baseline["next_opening_transport_verified"]
    specification = load(baseline["specification"])
    producer = checked(baseline["producer"])
    tree = ast.parse(producer.read_text(), str(producer))
    trial = next(node for node in tree.body if isinstance(node, ast.Try))
    stop = next(i for i, node in enumerate(trial.body) if ast.unparse(node) == "import ctypes")
    namespace = dict(globals(), SPEC=specification)
    exec(compile(ast.Module(body=trial.body[:stop], type_ignores=[]), str(producer), "exec"), namespace)
    return namespace, baseline


def current_direction(name, data, saved, tau):
    field = np.zeros_like(saved[name])
    field[..., tau] = data
    return field


def compare_physical_opening(definition, scope, slopes):
    settings = scope["settings"]
    saved = scope["saved"]
    rho = L(settings["rho_0"])
    tau, taup1 = (int(saved[key]) for key in ("tau", "taup1"))
    pair = scope["pair"]
    mp, exact = (scope[key] for key in ("mp", "exact"))
    energy, eos = scope["finite_energy"], scope["eos"]
    original = {}
    for beta, run in definition["signed_openings"].items():
        opening, pressure, surface = (load(run[name]) for name in ("opening", "pressure", "surface"))
        check(opening["next_opening_transport_verified"] and pressure["independent_density_pressure_response_verified"]
              and surface["usable_existing_surface_input"], f"verified native pressure and surface at {beta}")
        prefix = arrays(opening["native_prethermodynamic_state"])
        corrections = arrays(pressure["pressure_correction"])
        original[beta] = {
            axis: (prefix[axis][..., taup1].astype(L), corrections[axis][..., taup1].astype(L)) for axis in ("u", "v")
        }
        original[beta]["fluxes"] = surface["columns"]

    faces = sorted({(axis, a, b) for x, y in pair
                    for axis, a, b in (("u", x - 1, y), ("u", x, y), ("v", x, y - 1), ("v", x, y))})
    delta_t = exact(settings["dt_tracer"])
    zero_opening = arrays(load(definition["zero_second_opening"])["next_opening"])
    reports = {}
    for radius in ("0.001", "0.0003"):
        h = L(radius)
        plus, minus = (original[key] for key in (radius, "-" + radius))
        faces_result = []
        for axis, x, y in faces:
            wet = saved[f"mask{axis.upper()}"][x, y]
            if not wet.any():
                continue
            base = (original["0"][axis][0][x, y, wet] + original["0"][axis][1][x, y, wet])
            observed = sum((p[x, y, wet] - m[x, y, wet]) / 2 for p, m in zip(plus[axis], minus[axis], strict=True))
            predicted = h * slopes[axis][x, y, wet, taup1].astype(L)
            mass = rho * L(saved[f"area_{axis}"][x, y]) * saved["dzt"][wet].astype(L)
            absolute = np.dot(mass, abs(base * observed))
            error = np.dot(mass, abs(base * (observed - predicted)))
            roundoff = 500 * EPS * np.dot(mass, base**2)
            check(error <= L(".01") + L(".002") * absolute + roundoff,
                  f"original signed second-opening kinetic direction {axis}-{x}-{y} {radius}")
            faces_result.append(dict(face=[axis, x, y], error_J=float(error), observed_J=float(absolute),
                                     native_roundoff_allowance_J=float(roundoff)))
        surface_result = []
        for i, (x, y) in enumerate(pair):
            wet = saved["maskT"][x, y]
            pressure = abs(saved["zt"][wet])
            widths = saved["dzt"][wet]
            represented = [
                [exact(a) + exact(b) for a, b in zip(
                    zero_opening["prevertical_high"][j, x, y, wet], zero_opening["prevertical_low"][j, x, y, wet],
                    strict=True,
                )]
                for j in range(2)
            ]

            def work(flux):
                endpoint = [row.copy() for row in represented]
                for j, change in enumerate(flux):
                    endpoint[j][-1] += delta_t * change / exact(widths[-1])
                return energy(*represented, *endpoint, pressure, widths, exact(rho), exact(saved["area_t"][x, y]), eos)

            measured = []
            predicted = []
            for j, name in enumerate(("forc_temp_surface", "forc_salt_surface")):
                a, b = (sample["fluxes"][i] for sample in (plus, minus))
                change = sum(exact(a[key][j]) - exact(b[key][j]) for key in ("native_surface", "analytic_offsets")) / 2
                measured.append(change)
                predicted.append(mp.mpf(radius) * exact(slopes[name][x, y]))
            observed_work, predicted_work = work(measured), work(predicted)
            surface_error = abs(predicted_work - observed_work)
            check(surface_error <= mp.mpf(".01") + mp.mpf(".002") * abs(observed_work),
                  f"original signed surface pressure work {(x, y)} {radius}")
            surface_result.append(dict(cell=[x, y], observed_pressure_work_J=float(observed_work),
                                       independent_error_J=float(surface_error)))
        reports[radius] = dict(momentum=faces_result, surface=surface_result)
    return reports


try:
    definition = json.loads(SP.read_text())
    checked(definition["producer"])
    seed = load(definition["first_prognostic_seed"])
    pressure = load(definition["first_thermodynamic_seed"])
    check(seed["first_prognostic_seed_verified"] and pressure["first_rotated_pressure_and_stratification_direction_verified"],
          "independently verified first state and pressure seeds")
    scope, baseline = open_setup(definition)
    jax, jnp = (scope[name] for name in ("jax", "jnp"))
    ocean, params, saved = (scope[name] for name in ("ocean", "parameters", "saved"))
    clocks = {name: int(saved[name]) for name in ("tau", "taum1")}
    first = arrays(seed["directions"])
    thermo = arrays(pressure["directions"])
    tau = clocks["tau"]
    fields = {}
    for name in ("u", "v", "w", "tke", "eke", "temp", "salt"):
        fields[name] = current_direction(name, first[name], saved, tau)
    for name in ("rho", "Nsqr", "Hd"):
        fields[name] = current_direction(name, thermo[name] + thermo[f"{name}_low"], saved, tau)
    for name in ("int_drhodT", "int_drhodS"):
        fields[name] = current_direction(name, thermo[name], saved, tau)
    fields["prho"] = thermo["prho"]
    fields["tke"][..., clocks["taum1"]] = first["tke_previous"]
    fields["dtke"] = current_direction("dtke", first["dtke_previous"], saved, clocks["taum1"])
    direction = {name: jnp.asarray(value) for name, value in fields.items()}
    out_fields = (
        "u", "v", "du", "dv", "du_mix", "dv_mix", "p_hydro", "psi", "dpsi", "dpsin",
        "forc_temp_surface", "forc_salt_surface", "forc_tke_surface", "kappaM", "kappaH", "mxl", "sqrttke",
        "K_diss_v", "K_diss_h", "K_diss_gm", "K_diss_bot", "K_gm", "K_iso", "eke_len", "sqrteke",
    )

    def momentum_prefix(beta, values, changes):
        state = ocean.prepared._make_state(values, params)
        with scope["tracing_context"](), state.variables.unlock():
            state.variables.update({key: getattr(values, key) + beta * change for key, change in changes.items()})
            out = scope["dynamics_to_tracers"](ocean.sim, state)
            return {key: getattr(out, key) for key in out_fields}, state._solver_residual_ok

    @jax.jit
    def derive(values, changes):
        dtype = values.temp.dtype
        return jax.jvp(lambda beta: momentum_prefix(beta, values, changes),
                       (jnp.zeros((), dtype=dtype),), (jnp.ones((), dtype=dtype),), has_aux=True)

    report["stage"] = "one native momentum and restoring product on the accepted opening"
    save()
    import ctypes
    import gc

    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    primal, slopes, residual_ok = jax.device_get(derive(scope["final_variables"], direction))
    report["prefix_products"] = 1
    check(residual_ok, "original native pressure residual")
    earlier = arrays(baseline["native_prethermodynamic_state"])
    for name in out_fields:
        scale = max(np.max(abs(earlier[name])), np.finfo(float).tiny)
        check(np.max(abs(primal[name] - earlier[name])) <= 500 * EPS * scale, f"unchanged original second {name}")
        check(np.isfinite(slopes[name]).all(), f"finite independent direction of second {name}")
    path = OUT / "momentum-restoring-directions.npz"
    np.savez_compressed(path, **slopes)
    report["directions"] = ref(path)
    report["stage"] = "original signed physical comparisons"
    save()
    observations = compare_physical_opening(definition, scope, slopes)
    report.update(status="verified", stage="complete",
                  second_momentum_and_surface_directions_verified=True,
                  complete_second_opening_verified=False, two_step_mixing_tangent_accepted=False,
                  comparisons=observations)
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(specification=ref(SP), producer=ref(__file__))
    save()
print(json.dumps({key: report.get(key) for key in ("status", "stage", "error")}), flush=True)
if report["status"] != "verified":
    raise SystemExit(1)
