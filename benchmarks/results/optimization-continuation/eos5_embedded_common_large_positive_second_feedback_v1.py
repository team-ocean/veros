"""Test pressure and forcing feedback at the evolved controlled opening."""
from pathlib import Path
import ast
import hashlib
import json
import os
import sys
import traceback
import time

import numpy as np

B = Path(__file__).resolve().parent
STEM = "eos5-embedded-common-large-positive-second-feedback-v1"
SP = B / (STEM + "-specification.json")
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(SP.read_text())
L = np.longdouble
EPS = L(np.finfo(float).eps)
start = time.perf_counter()
report = dict(status="running", stage="admission", checks=[], native_steps=0, candidate_steps=0)


def ref(p):
    p = Path(p)
    with p.open("rb") as f:
        return dict(path=str(p), sha256=hashlib.file_digest(f, "sha256").hexdigest())


def checked(item):
    p = Path(item["path"])
    assert ref(p) == item, p
    return p


def save():
    report["seconds"] = time.perf_counter() - start
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(value, name):
    report["checks"].append(dict(name=name, passed=bool(value)))
    save()
    assert value, name


try:
    checked(SPEC["producer"])
    for source in SPEC["sources"]:
        checked(source)
    meta = json.loads(checked(SPEC["historical"]).read_text())
    with np.load(checked(SPEC["state"]), allow_pickle=False) as f:
        original_archive = dict(f)
    transport = json.loads(checked(SPEC["transport_record"]).read_text())
    check(transport["next_opening_transport_verified"], "the second signed tracer transport is verified")
    with np.load(checked(transport["accepted_state"]), allow_pickle=False) as f:
        archive = dict(f)
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["VEROS_ASSET_DIR"] = SPEC["asset_directory"]
    sys.path.insert(0, SPEC["source_root"])
    from benchmarks.ad_demos.baseline import configure

    configure("cpu")
    import jax
    import jax.numpy as jnp
    from benchmarks.ad_demos.matrix import CASES
    from benchmarks.ad_demos.research_ocean import ResearchOcean
    from veros.core import eke, friction, thermodynamics, tke

    config = dict(meta["config"], device="cpu")
    ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
    settings = dict(ocean.sim.state.settings.items())
    check(settings == meta["response_settings"], "all original ordinary-step settings and clocks")
    check(
        int(archive["itt"]) == int(original_archive["itt"]) + 1
        and float(archive["time"]) == float(original_archive["time"]) + settings["dt_tracer"],
        "the native sources come from the original controlled first-step state",
    )
    outgoing = ocean.prepared.replace_variables(
        ocean.initial, **{key: jnp.asarray(archive[key]) for key in ocean.initial.variables.fields()}
    )
    parameters = {
        key.removeprefix("parameter_"): jnp.asarray(value)
        for key, value in original_archive.items()
        if key.startswith("parameter_")
    }
    pair = ((29, 5), (30, 5))
    faces = sorted(
        {(axis, a, b) for x, y in pair for axis, a, b in (("u", x - 1, y), ("u", x, y), ("v", x, y - 1), ("v", x, y))}
    )
    captures = {}

    def extract(value):
        return jnp.stack(tuple(value[x, y] for x, y in pair))

    def face_extract(u, v):
        fields = dict(u=u, v=v)
        return jnp.stack(tuple(fields[a][x, y] for a, x, y in faces))

    def observe(stage, **fields):
        names = tuple(fields)

        def store(*values):
            assert stage not in captures, stage
            captures[stage] = {k: np.array(v, copy=True) for k, v in zip(names, values, strict=True)}

        jax.debug.callback(store, *fields.values(), ordered=True)

    native_friction = friction.implicit_vert_friction
    native_tracers = thermodynamics.vertmix_tempsalt
    native_eke = eke.integrate_eke_kernel
    native_tke = tke.integrate_tke_kernel

    # Change only the donor damping on the two participating columns. The
    # unscaled loss coefficient still supplies the rate delivered to turbulence.
    kernel_path = checked(SPEC["eddy_kernel"])
    kernel_text = kernel_path.read_text()
    target = next(
        n for n in ast.parse(kernel_text).body if isinstance(n, ast.FunctionDef) and n.name == "integrate_eke_kernel"
    )
    replacement = ast.get_source_segment(kernel_text, target)
    line = "    c_int = settings.eke_c_eps * vs.sqrteke / vs.eke_len * vs.maskW"
    assert replacement.count(line) == 1 and replacement.count("settings.dt_tracer * c_int") == 3
    replacement = replacement.replace("settings.dt_tracer * c_int", "settings.dt_tracer * damping")
    replacement = replacement.replace(
        line,
        line
        + """
    transfer = npx.ones_like(c_int)
    transfer = update(transfer, at[29,5], settings.dt_mom/settings.dt_tracer)
    transfer = update(transfer, at[30,5], settings.dt_mom/settings.dt_tracer)
    damping = c_int*transfer
""",
    )

    def observe_eddy(phase, **fields):
        observe(
            "eddy_system_" + phase,
            **{key: jnp.stack(tuple(field[x - 2, y - 2] for x, y in pair)) for key, field in fields.items()},
        )

    def instrument(phase, expression):
        anchor = "    sol = utilities.solve_implicit(a_tri, b_tri, c_tri, d_tri, water_mask, b_edge=b_tri_edge, edge_mask=edge_mask)"
        assert expression.count(anchor) == 1
        expression = expression.replace(
            anchor,
            anchor
            + f"""
    observe_eddy({phase!r}, lower=a_tri, upper=c_tri, diagonal=b_tri,
                 bottom=b_tri_edge, rhs=d_tri, width=interior_width, delta=delta,
                 coefficient=c_int[2:-2,2:-2], solution=sol, forcing=forc[2:-2,2:-2])
""",
        )
        scope = dict(vars(eke), observe_eddy=observe_eddy)
        exec(compile("@veros_kernel\n" + expression, str(kernel_path), "exec"), scope)
        return scope["integrate_eke_kernel"]

    ordinary_eddy = instrument("ordinary", ast.get_source_segment(kernel_text, target))
    paired_eddy = instrument("paired", replacement)

    def read_friction(state):
        vs = state.variables
        observe("friction_open", velocity=face_extract(vs.u[..., vs.tau], vs.v[..., vs.tau]), viscosity=vs.kappaM)
        result = native_friction(state)
        observe(
            "friction_close",
            velocity=face_extract(result.u[..., vs.taup1], result.v[..., vs.taup1]),
            tendency=face_extract(result.du_mix, result.dv_mix),
            credit=extract(result.K_diss_v),
        )
        return result

    def read_tracers(state):
        vs = state.variables
        observe(
            "tracer_open",
            T=extract(vs.temp[..., vs.taup1]),
            S=extract(vs.salt[..., vs.taup1]),
            surface_T=extract(vs.forc_temp_surface),
            surface_S=extract(vs.forc_salt_surface),
            momentum=face_extract(vs.u[..., vs.taup1], vs.v[..., vs.taup1]),
        )
        result = native_tracers(state)
        observe("tracer_close", T=extract(result.temp[..., vs.taup1]), S=extract(result.salt[..., vs.taup1]))
        return result

    def read_eke(state):
        vs = state.variables
        ordinary = ordinary_eddy(state)
        evolved = paired_eddy(state)
        selection = jnp.zeros_like(vs.kbot, dtype=bool)
        for x, y in pair:
            selection = selection.at[x, y].set(True)
        patch = jnp.where(selection[..., None], evolved.eke[..., vs.taup1], ordinary.eke[..., vs.taup1])
        result = ordinary._replace(
            eke=ordinary.eke.at[..., vs.taup1].set(patch),
            eke_diss_iw=jnp.where(selection[..., None], evolved.eke_diss_iw, ordinary.eke_diss_iw),
        )
        observe(
            "eddy_stock_comparison",
            prior=extract(vs.eke[..., vs.tau]),
            ordinary=extract(ordinary.eke[..., vs.taup1]),
            paired=extract(result.eke[..., vs.taup1]),
            ordinary_rate=extract(ordinary.eke_diss_iw),
            active_rate=extract(result.eke_diss_iw),
            exterior_equal=jnp.all(
                ordinary.eke[..., vs.taup1]
                == jnp.where(selection[..., None], ordinary.eke[..., vs.taup1], result.eke[..., vs.taup1])
            ),
        )
        observe("new_eddy_transfer", iw=extract(result.eke_diss_iw), tke=extract(result.eke_diss_tke))
        return result

    def read_tke(state):
        vs = state.variables
        rates = (
            "K_diss_v",
            "P_diss_v",
            "P_diss_adv",
            "P_diss_nonlin",
            "K_diss_bot",
            "eke_diss_tke",
            "eke_diss_iw",
            "forc_tke_surface",
        )
        observe(
            "TKE_open",
            **{name: extract(getattr(vs, name)) for name in rates},
            energy=extract(vs.tke[..., vs.tau]),
            prior_advection=extract(vs.dtke[..., vs.taum1]),
        )
        result = native_tke(state)
        observe(
            "TKE_close",
            energy=extract(result.tke[..., vs.taup1]),
            dissipation=extract(result.tke_diss),
            surface_correction=extract(result.tke_surf_corr),
            advection=extract(result.dtke[..., vs.tau]),
        )
        return result

    import ctypes
    import gc

    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    with np.load(checked(transport["next_opening"]), allow_pickle=False) as file:
        tracer_inputs = dict(file)

    def observed_transport(key):
        indices = np.asarray(pair)
        return tracer_inputs[key][:, indices[:, 0], indices[:, 1], :]

    report["stage"] = "native forecasts with amplified tracer carry"
    save()
    held = json.loads(checked(SPEC["sources_result"]).read_text())
    with np.load(checked(held["boundaries"]), allow_pickle=False) as retained:
        baseline = dict(retained)
    check(
        held["second_signed_native_sources_measured"],
        "reuse the independently verified conditional native sources",
    )
    from types import SimpleNamespace

    sys.path.insert(0, SPEC["mpmath_path"])
    import mpmath as mp
    from eos5_column_reference_v2 import exact, functions, finite_energy

    mp.mp.dps = 80
    eos = functions(
        checked(SPEC["eos"]).read_text(),
        SimpleNamespace(asarray=lambda x: x, maximum=max, sqrt=mp.sqrt, log=mp.log),
    )

    corrections = {name: archive[name + "_low"] for name in ("temp", "salt", "rho", "Hd", "Nsqr", "eke")}
    tau = int(archive["tau"])
    for name, derivative in (("int_drhodT", "gsw_dHdT"), ("int_drhodS", "gsw_dHdS")):
        correction = np.zeros_like(archive[name])
        for x, y in pair:
            for k in np.flatnonzero(archive["maskT"][x, y]):
                cell = x, y, k, tau
                s, t = (exact(archive[field][cell]) for field in ("salt", "temp"))
                ds, dt_ = (exact(corrections[field][cell]) for field in ("salt", "temp"))
                pressure = abs(exact(archive["zt"][k]))
                derivative_eos = eos[derivative]
                correction[cell] = float(
                    -(exact(1024.0) / exact(9.81))
                    * (derivative_eos(s + ds, t + dt_, pressure) - derivative_eos(s, t, pressure))
                )
        corrections[name] = correction
    radii = SPEC["radii"]
    outputs = {}
    friction.implicit_vert_friction = read_friction
    thermodynamics.vertmix_tempsalt = read_tracers
    eke.integrate_eke_kernel = read_eke
    tke.integrate_tke_kernel = read_tke
    try:
        for scale in (0, *[sign * radius for radius in radii for sign in (1, -1)]):
            captures.clear()
            fields_at_scale = {}
            for name, offset in corrections.items():
                fields_at_scale[name] = jnp.asarray(archive[name] + scale * offset)
            trial = ocean.prepared.replace_variables(outgoing, **fields_at_scale)
            future, _ = ocean.prepared.step(trial, parameters=parameters)
            jax.block_until_ready(future)
            jax.effects_barrier()
            report["native_steps"] += 1
            ocean.prepared.check_status(future)
            outputs[scale] = {
                f"{stage}_{key}": value for stage, data in captures.items() for key, value in data.items()
            }
            save()
    finally:
        friction.implicit_vert_friction = native_friction
        thermodynamics.vertmix_tempsalt = native_tracers
        eke.integrate_eke_kernel = native_eke
        tke.integrate_tke_kernel = native_tke
    check(
        all(np.array_equal(value, baseline[name]) for name, value in outputs[0].items()),
        "the zero-perturbation replay exactly recovers all measured physical source fields",
    )

    dt, tr, rho = (L(settings[key]) for key in ("dt_mom", "dt_tracer", "rho_0"))
    h, d = (archive[key].astype(L) for key in ("dzt", "dzw"))
    w = d.copy()
    w[-1] /= 2
    compensated = observed_transport("prevertical_low")
    independent = {}
    for scale in radii:
        independent[scale] = {
            name: (outputs[scale][name].astype(L) - outputs[-scale][name].astype(L)) / (2 * scale)
            for name, value in outputs[0].items()
            if value.dtype.kind == "f"
        }

    captured = OUT / "amplified-native-differences.npz"
    np.savez_compressed(
        captured, **{f"{radius}_{key}": value for radius, data in independent.items() for key, value in data.items()}
    )
    report["amplified_differences"] = ref(captured)
    report["stage"] = "pressure and work contractions"
    save()

    rows = []
    comparisons = {}
    for radius, deltas in independent.items():
        row = {}
        for i, (x, y) in enumerate(pair):
            wet = archive["maskT"][x, y]
            wet_w = archive["maskW"][x, y]
            area = L(archive["area_t"][x, y])
            pressure = abs(archive["zt"][wet])
            weights = rho * area * w[wet_w]
            prefix = f"{x},{y} "
            high = [list(map(exact, baseline["tracer_open_" + key][i, wet])) for key in ("T", "S")]
            extra = [
                deltas["tracer_open_" + key][i, wet] - compensated[j, i, wet].astype(L)
                for j, key in enumerate(("T", "S"))
            ]
            forcing = [np.zeros(np.sum(wet), dtype=L), np.zeros(np.sum(wet), dtype=L)]
            for j, key in enumerate(("T", "S")):
                forcing[j][-1] = tr / h[-1] * deltas["tracer_open_surface_" + key][i]

            def pressure_change(parts):
                endpoint = [
                    [value + exact(increment) for value, increment in zip(tracer, difference, strict=True)]
                    for tracer, difference in zip(high, parts, strict=True)
                ]
                return L(str(finite_energy(*high, *endpoint, pressure, h[wet], rho, area, eos)))

            row[prefix + "prevertical tracer pressure feedback"] = pressure_change(extra)
            row[prefix + "surface tracer pressure feedback"] = pressure_change(forcing)
            for source in ("P_diss_adv", "K_diss_bot", "eke_diss_iw", "eke_diss_tke"):
                row[prefix + "turbulence work " + source] = dt * np.dot(weights, deltas["TKE_open_" + source][i, wet_w])
            row[prefix + "wind turbulence work"] = dt * rho * area * deltas["TKE_open_forc_tke_surface"][i]
            row[prefix + "explicit turbulence transport"] = tr * np.dot(
                weights, (L("1.5") + L(settings["AB_eps"])) * deltas["TKE_close_advection"][i, wet_w]
            )
        for i, (axis, x, y) in enumerate(faces):
            wet = archive["mask" + axis.upper()][x, y]
            if not np.any(wet):
                continue
            weights = rho * L(archive["area_" + axis][x, y]) * h[wet]
            velocity = baseline["tracer_open_momentum"][i, wet].astype(L)
            dv = deltas["tracer_open_momentum"][i, wet]
            row[f"{axis},{x},{y} kinetic energy after momentum"] = np.dot(weights * velocity, dv)
        comparisons[radius] = row
    significant = []
    unresolved = []
    for name, coarse in comparisons[radii[0]].items():
        fine = comparisons[radii[1]][name]
        error = abs(coarse - fine)
        maximum = max(abs(coarse), abs(fine))
        minimum = min(abs(coarse), abs(fine))
        if maximum + error <= L(".01"):
            classification = "resolved below work floor"
        elif coarse * fine > 0 and minimum - error > L(".01"):
            classification = "material"
            significant.append(name)
        else:
            classification = "unresolved"
            unresolved.append(name)
        rows.append(dict(effect=name, estimates_J=[float(coarse), float(fine)], classification=classification))
    report["feedback"] = rows
    check(all(np.isfinite(item["estimates_J"]).all() for item in rows), "all independent work differences are finite")
    check(not unresolved, "both independent radii distinguish which physical terms exceed the original work floor")
    report.update(
        status="verified",
        stage="complete",
        feedback_screen_verified=True,
        needs_native_feedback=bool(significant),
        significant_effects=significant,
        scope="Native centered differences assess feedback of the two transported tracer parts on the next ordinary forecast, with the paired eddy donor. The two larger radii lift the small parts above storage rounding. These previews do not generate or accept a second corrected vertical state.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "native_steps", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
