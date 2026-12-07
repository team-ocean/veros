"""Measure the evolved controlled branch’s native turbulence and eddy sources."""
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
STEM = "eos5-embedded-common-large-positive-second-sources-v1"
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
    report["stage"] = "ordinary Veros step"
    save()
    friction.implicit_vert_friction = read_friction
    thermodynamics.vertmix_tempsalt = read_tracers
    eke.integrate_eke_kernel = read_eke
    tke.integrate_tke_kernel = read_tke
    try:
        incoming, _ = ocean.prepared.step(outgoing, parameters=parameters)
        jax.block_until_ready(incoming)
        jax.effects_barrier()
    finally:
        friction.implicit_vert_friction = native_friction
        thermodynamics.vertmix_tempsalt = native_tracers
        eke.integrate_eke_kernel = native_eke
        tke.integrate_tke_kernel = native_tke
    report["native_steps"] = 1
    ocean.prepared.check_status(incoming)
    check(
        int(incoming.variables.itt) == int(archive["itt"]) + 1
        and float(incoming.variables.time) == float(archive["time"]) + settings["dt_tracer"],
        "ordinary step advances its original clocks and passes native sanity checks",
    )
    check(
        list(captures)
        == [
            "friction_open",
            "friction_close",
            "tracer_open",
            "tracer_close",
            "eddy_system_ordinary",
            "eddy_system_paired",
            "eddy_stock_comparison",
            "new_eddy_transfer",
            "TKE_open",
            "TKE_close",
        ],
        "full native sequence observed exactly once",
    )

    capture_file = OUT / "ordinary-step-boundaries.npz"
    np.savez_compressed(
        capture_file, **{k + "_" + field: v for k, values in captures.items() for field, v in values.items()}
    )
    report["boundaries"] = ref(capture_file)
    report["stage"] = "independent native transport and donor observations"
    save()
    with np.load(checked(transport["next_opening"]), allow_pickle=False) as retained:
        transport_data = dict(retained)
    dt, tr, rho = (L(settings[key]) for key in ("dt_mom", "dt_tracer", "rho_0"))
    dims = archive["dzw"].astype(L)
    dims[-1] /= 2
    opening = captures["tracer_open"]
    for j, field in enumerate(("T", "S")):
        bucket = np.stack([transport_data["prevertical_high"][j, x, y] for x, y in pair])
        check(np.array_equal(bucket, opening[field]), "the live signed tracer preview reproduces the measured opening")
    check(
        np.array_equal(captures["friction_open"]["viscosity"], transport_data["viscosity"]),
        "the live signed momentum viscosity reproduces the measured opening",
    )
    originals = captures["eddy_system_ordinary"]
    proposed = captures["eddy_system_paired"]
    for name in ("rhs", "delta", "width", "coefficient", "forcing"):
        check(np.array_equal(originals[name], proposed[name]), "both native eddy laws share the same " + name)

    eddy = captures["eddy_stock_comparison"]
    open_tke, close_tke = (captures[name] for name in ("TKE_open", "TKE_close"))
    rows = []
    rates = (
        ("K_diss_v", 1),
        ("K_diss_bot", 1),
        ("P_diss_v", -1),
        ("P_diss_adv", -1),
        ("P_diss_nonlin", -1),
        ("eke_diss_iw", 1),
        ("eke_diss_tke", 1),
    )
    eps = L(settings["AB_eps"])
    for i, (x, y) in enumerate(pair):
        wet = archive["maskW"][x, y]
        area = L(archive["area_t"][x, y])
        cell_mass = rho * area * dims[wet]
        debit = tr * np.dot(cell_mass, eddy["ordinary_rate"][i, wet].astype(L))
        debit -= np.dot(cell_mass, eddy["paired"][i, wet].astype(L) - eddy["ordinary"][i, wet].astype(L))
        credit = dt * np.dot(cell_mass, open_tke["eke_diss_iw"][i, wet].astype(L))
        check(
            np.array_equal(eddy["active_rate"][i, wet], open_tke["eke_diss_iw"][i, wet]),
            "the live signed turbulence reads the paired donor rate once",
        )
        source = sum(sign * open_tke[name][i, wet].astype(L) for name, sign in rates)
        transport_t = tr * (
            (L("1.5") + eps) * close_tke["advection"][i, wet].astype(L)
            - (L(".5") + eps) * open_tke["prior_advection"][i, wet].astype(L)
        )
        diss = dt * close_tke["dissipation"][i, wet].astype(L)
        surface = dt * rho * area * (L(open_tke["forc_tke_surface"][i]) + L(close_tke["surface_correction"][i]))
        stock_change = close_tke["energy"][i, wet].astype(L) - open_tke["energy"][i, wet].astype(L)
        tke_error = np.dot(cell_mass, stock_change - dt * source - transport_t + diss) - surface
        check(abs(tke_error) <= L(".01"), "independent native turbulence budget for the signed second opening")
        check(
            np.all(np.isfinite(eddy["paired"][i, wet])) and np.all(eddy["paired"][i, wet] >= 0),
            "the measured signed donor retains finite positive stock",
        )
        rows.append(
            dict(
                cell=[x, y],
                uncompensated_paired_error_J=float(debit - credit),
                legacy_debit_qualifies=bool(abs(debit - credit) <= L(".01")),
                native_turbulent_budget_error_J=float(tke_error),
                carried_low_stock_J=float(
                    np.dot(cell_mass, archive["eke_low"][x, y, wet, int(archive["tau"])].astype(L))
                ),
            )
        )
        report["columns"] = rows
        save()
    check(eddy["exterior_equal"], "native eddy update is unchanged in every exterior column")
    report.update(
        status="verified",
        stage="complete",
        second_signed_native_sources_measured=True,
        complete_paired_compensated_transfer_accepted=False,
        scope="A native preview at the second controlled opening retains its actual signed tracer and turbulence sources. The two captured implicit eddy laws share the same physical terms. The reported raw paired debit uses ordinary stock precision and does not preserve the carried eddy low part. Its observed status is retained. The compensated donor transfer remains to be verified.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "native_steps", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
