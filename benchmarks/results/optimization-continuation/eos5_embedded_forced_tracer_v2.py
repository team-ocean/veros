"""Replay the original signed control trajectories in the reusable Veros pair."""
from pathlib import Path
import ast
import hashlib
import json
import os
import sys
import time
import traceback

import numpy as np

os.environ["JAX_PLATFORMS"] = "cpu"
B = Path(__file__).resolve().parent
STEM = "eos5-embedded-forced-tracer-v2"
SP = B / (STEM + "-specification.json")
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(SP.read_text())
L = np.longdouble
report = dict(status="running", stage="admission", checks=[], physical_roots=0, momentum_stages=0)
start = time.perf_counter()


def ref(p):
    p = Path(p)
    with p.open("rb") as f:
        return dict(path=str(p), sha256=hashlib.file_digest(f, "sha256").hexdigest())


def checked(v):
    p = Path(v["path"])
    assert ref(p) == v, p
    return p


def load(v):
    return json.loads(checked(v).read_text())


def arrays(v):
    with np.load(checked(v), allow_pickle=False) as z:
        return dict(z)


def save():
    report["seconds"] = time.perf_counter() - start
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(value, name):
    report["checks"].append(dict(name=name, passed=bool(value)))
    save()
    assert value, name


label = "common"


def snapshot(name, fields):
    path = OUT / f"{label}-{name}.npz"
    np.savez_compressed(path, **fields)
    return ref(path)


def same(actual, expected):
    return np.allclose(actual, expected, rtol=1e-11, atol=1e-16)


def initial_state(archive, past_shear, indices, settings, beta):
    tau = int(archive["tau"])
    h, d = archive["dzt"], archive["dzw"]
    E = archive["tke"][..., tau]
    N = archive["Nsqr"][..., tau]
    sqrtE = np.sqrt(np.maximum(E, 0.0))
    length = np.sqrt(2.0) * sqrtE / np.sqrt(np.maximum(1e-12, N)) * archive["maskW"]
    for k in range(len(h) - 2, -1, -1):
        length[..., k] = np.minimum(length[..., k], length[..., k + 1] + h[k + 1])
    length[..., -1] = np.minimum(length[..., -1], settings["mxl_min"] + h[-1])
    for k in range(1, len(h)):
        length[..., k] = np.minimum(length[..., k], length[..., k - 1] + h[k])
    mu = np.maximum(
        settings["kappaM_min"],
        np.minimum(settings["kappaM_max"], settings["c_k"] * np.maximum(length, settings["mxl_min"]) * sqrtE),
    )
    bottoms = [int(archive["kbot"][xy]) - 1 for xy in indices]
    columns = []
    all_faces = set()
    for i, ((x, y), k) in enumerate(zip(indices, bottoms)):
        all_faces.update((("u", x - 1, y), ("u", x, y), ("v", x, y - 1), ("v", x, y)))
        high = np.stack(tuple(archive[key][x, y, k:, tau] for key in ("temp", "salt")))
        width = d[k:].copy()
        width[-1] /= 2
        z = archive["zw"][k:]
        bg = np.maximum(settings["kappaH_min"], (0.8 + 1.05 / settings["pi"] * np.arctan((-z - 2500.0) / 222.2)) * 1e-4)
        bg[-1] = 0
        energy = E[x, y, k:] * np.exp(beta if i == 0 else 0.0)
        columns.append(
            Column(
                high,
                np.zeros_like(high),
                energy,
                N[x, y, k:],
                past_shear[x - 2, y - 2, k:],
                archive["eke"][x, y, k:, tau],
                archive["eke_diss_iw"][x, y, k:],
                h[k:],
                d[k:],
                width,
                np.abs(archive["zt"][k:]),
                bg,
                float(archive["area_t"][x, y]),
            )
        )
    faces = []
    order = []
    for axis, x, y in sorted(all_faces):
        wet = archive["mask" + axis.upper()][x, y]
        if not np.any(wet):
            continue
        k = int(np.argmax(wet))
        check(np.all(wet[k:]) and k < len(wet) - 1, "unchanged native complete wet faces")
        neighbors = ((x, y), (x + 1, y) if axis == "u" else (x, y + 1))
        sides = []
        for xy in neighbors:
            if xy in indices:
                i = indices.index(xy)
                sides.append(Side(i, k - bottoms[i]))
            else:
                sides.append(Side(None, exterior_viscosity=mu[xy][k:-1].copy()))
        faces.append(
            WetFace(
                archive[axis][x, y, k:, tau],
                h[k:],
                d[k:-1],
                float(archive["area_" + axis][x, y]),
                tuple(sides),
            )
        )
        order.append((axis, x, y))
    check(len(columns) == 2 and len(faces) == 5 and len(all_faces) == 7, "original face topology")
    return columns, faces, order


def cn_forced(old, diffusion, h, d, dt, flux):
    n = len(h)
    matrix = mp.matrix(n)
    for j, value in enumerate(diffusion[:-1]):
        q = exact(value) / exact(d[j])
        left, right = q / exact(h[j]), q / exact(h[j + 1])
        matrix[j, j] -= left
        matrix[j, j + 1] += left
        matrix[j + 1, j] += right
        matrix[j + 1, j + 1] -= right
    rhs = (mp.eye(n) + exact(dt) / 2 * matrix) * mp.matrix(old)
    rhs[n - 1] += exact(dt) * exact(flux) / exact(h[-1])
    return list(mp.lu_solve(mp.eye(n) - exact(dt) / 2 * matrix, rhs))


def map_resolved_work(blob, archive, pair, cols, dt, rho):
    all_faces = sorted({face for x, y in pair for face in (("u", x - 1, y), ("u", x, y), ("v", x, y - 1), ("v", x, y))})
    work = [np.zeros(len(c.energy), dtype=L) for c in cols]
    loss = np.zeros(len(cols), dtype=L)
    fresh_shear = [np.zeros_like(w) for w in work]
    bound = np.zeros_like(loss)
    for (axis, x, y), u0, u1 in zip(
        all_faces, blob["friction_open_velocity"], blob["friction_close_velocity"], strict=True
    ):
        wet = archive["mask" + axis.upper()][x, y]
        if not np.any(wet):
            continue
        bottom = int(np.flatnonzero(wet)[0])
        u0, u1 = (f[wet].astype(L) for f in (u0, u1))
        area = L(archive[f"area_{axis}"][x, y])
        owners = ((x, y), (x + 1, y) if axis == "u" else (x, y + 1))
        coefficients = blob["friction_open_viscosity"].astype(L)
        nu = (coefficients[owners[0]][bottom:-1] + coefficients[owners[1]][bottom:-1]) / 2
        spacing = archive["dzw"][bottom:-1].astype(L)
        before, after = np.diff(u0) / spacing, np.diff(u1) / spacing
        midpoint = (before + after) / 2
        power = nu * after * midpoint
        real_energy = rho * area * archive["dzt"][wet].astype(L)
        measured = np.dot(real_energy, (u0 - u1) * (u0 + u1) / 2)
        check(
            abs(dt * rho * area * np.dot(spacing, power) - measured) <= L(".01"),
            "original independent staggered resolved work",
        )
        for cell in owners:
            if cell in pair:
                i = pair.index(cell)
                offset = bottom - (int(archive["kbot"][cell]) - 1)
                extent = slice(offset, offset + len(power))
                share = area / (2 * L(cols[i].area))
                work[i][extent] += share * power
                fresh_shear[i][extent] += share * midpoint**2
                loss[i] += measured / 2
                bound[i] += 250 * np.finfo(float).eps * np.dot(real_energy, (u0**2 + u1**2) / 2)
    for i, c in enumerate(cols):
        check(
            np.all(work[i] >= 0)
            and abs(dt * rho * L(c.area) * np.dot(c.width.astype(L), work[i]) - loss[i]) <= L(".01"),
            "the column receives its precise share of resolved friction",
        )
    return work, dict(shear=tuple(np.asarray(x, dtype=float) for x in fresh_shear), assigned=loss, bounds=bound)


def audit_forced(result, column, original_snapshot, i, settings):
    host, state, trace = (result[k] for k in ("inputs", "output", "event"))
    dt, tr = map(L, result["clock"])
    area, rho = L(column.area), L(settings["rho_0"])
    h, d, p, w = (host[k] for k in ("h", "d", "pressure", "width"))
    n = len(h)
    old = [[exact(a) + exact(b) for a, b in zip(A, B)] for A, B in zip(host["high"], host["low"])]
    new = [[exact(a) + exact(b) for a, b in zip(A, B)] for A, B in zip(state["cn_high"], state["cn_low"])]
    kh = state["input_kh"]
    forc = host["surface_tracer_flux"]
    reference = [cn_forced(x, kh, h, d, tr, f) for x, f in zip(old, forc, strict=True)]
    for oldfield, newfield, theory, surface in zip(old, new, reference, forc, strict=True):
        error = abs(sum(exact(v) * (b - a) for v, a, b in zip(h, oldfield, newfield)) - exact(tr) * exact(surface))
        scale = max(mp.mpf(1), abs(sum(exact(v) * a for v, a in zip(h, oldfield))))
        check(
            error <= mp.mpf("1e-12") * scale
            and all(
                abs(got - expected) <= mp.mpf("1e-11") + mp.mpf("1e-12") * abs(expected)
                for got, expected in zip(newfield, theory)
            ),
            "original independent forced tracer solve and inventory",
        )
    independent = mp.mpf(0)
    for j in range(n - 1):
        P = exact(p[j])
        densities = []
        for T, S in (old, new):
            delta = G["gsw_rho"](S[j + 1], T[j + 1], P) - G["gsw_rho"](S[j], T[j], P)
            densities.append(-exact(settings["grav"]) / exact(rho) * delta / exact(d[j]))
        independent += exact(rho) * exact(area) * exact(tr) * exact(kh[j]) * exact(w[j]) * sum(densities) / 2
    check(abs(exact(state["work"]) - independent) <= mp.mpf(".01"), "original independent pressure-density mixing work")
    physical = dict(host, eke_rate=host["source_rate"])
    independent_tke, _ = localized_ode(physical, state, "DOP853", 6000, lagged_shear=host["preceding_shear"])
    check(
        all(same(trace[k], value) for k, value in independent_tke.items()),
        "original independent full-duration forced turbulence with DOP853",
    )
    # Shorter integration windows change only the independent numerical reference.
    # Each subwindow carries the independently computed physical ending state.
    substate = host["energy"]
    collected = []
    for _ in range(4):
        local = dict(physical, energy=substate, dt_mom=np.asarray(float(dt) / 4), dt_tracer=np.asarray(float(tr) / 4))
        part, _ = localized_ode(local, state, "RK45", 6000, lagged_shear=host["preceding_shear"])
        substate = part["end"]
        collected.append(part)
    moments = {key: np.mean([step[key] for step in collected], axis=0) for key in collected[0] if key != "end"}
    moments["end"] = substate
    check(
        all(same(trace[k], value) for k, value in moments.items()),
        "original RK45 tolerance on four carried verification subwindows",
    )
    old_ld = host["high"].astype(L) + host["low"].astype(L)
    delta = state["cn_delta"].astype(L)
    at, asalt = conjugates(old_ld[0], old_ld[1], delta[0], delta[1], p, F, 8)
    fT = kh[:-1].astype(L) * np.diff(old_ld[0] + delta[0] / 2) / d[:-1].astype(L)
    fS = kh[:-1].astype(L) * np.diff(old_ld[1] + delta[1] / 2) / d[:-1].astype(L)
    q = rho * area * tr
    internal = q * np.sum((at[:-1] - at[1:]) * fT + (asalt[:-1] - asalt[1:]) * fS)
    surface = q * (at[-1] * L(forc[0]) + asalt[-1] * L(forc[1]))
    actual_pe = finite_energy(*old, *new, p, h, rho, area, G)
    expected_pe = finite_energy(*old, *reference, p, h, rho, area, G)
    check(
        abs(exact(internal + surface) - actual_pe) <= mp.mpf(str(SPEC["PE_recovery_bound_J"]))
        and abs(expected_pe - actual_pe) <= mp.mpf(str(SPEC["PE_recovery_bound_J"])),
        "original finite pressure-energy check with explicit surface work",
    )
    stock_weight = rho * area * w.astype(L)
    donor = column.eddy_energy.astype(L) - result["eddy_energy"].astype(L)
    tke_loss = dt * state["heat"].astype(L)
    extra = dt * column.external_tke_rate.astype(L)
    difference = state["end"].astype(L) - column.energy.astype(L) - donor - extra + tke_loss
    total = (
        exact(np.dot(stock_weight, difference) - host["resolved_face_loss_J"] - surface)
        - (exact(internal) - independent)
        + actual_pe
    )
    check(
        abs(total) <= mp.mpf(str(SPEC["PE_recovery_bound_J"])),
        "original independent combined kinetic, tracer and turbulence energy bound",
    )
    expected_eddy = original_snapshot["eddy_stock_comparison_paired"][i, -n:]
    check(
        abs(np.dot(stock_weight, result["eddy_energy"] - expected_eddy.astype(L))) <= L(".01"),
        "the same physical eddy debit is consumed exactly once",
    )
    native_advection = tr * (
        (L("1.5") + L(settings["AB_eps"])) * original_snapshot["TKE_close_advection"][i, -n:]
        - (L(".5") + L(settings["AB_eps"])) * original_snapshot["TKE_open_prior_advection"][i, -n:]
    )
    carried = state["end"].astype(L) + native_advection
    check(np.all(carried > 0), "retaining the actual explicit advection leaves positive turbulence")
    return dict(
        work_J=float(independent),
        combined_energy_error_J=float(total),
        pressure_energy_error_J=float(exact(internal + surface) - actual_pe),
        minimum_turbulence_after_native_advection=float(np.min(carried)),
    )


try:
    checked(SPEC["producer"])
    for path in SPEC["sources"]:
        checked(path)
    cfg = checked(SPEC["configuration"])
    fn = next(
        node
        for node in ast.parse(cfg.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "configure"
    )
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(cfg), "exec"), globals())
    sys.path.insert(0, SPEC["worktree"])
    configure("cpu")
    sys.path.insert(0, SPEC["mpmath_path"])
    import jax
    import mpmath as mp
    from dataclasses import replace
    from types import SimpleNamespace
    from benchmarks.ad_demos.prepared_pair import (
        Column,
        Side,
        WetFace,
        _solve_column,
        _tracer_guesses,
        _viscosity,
        _evaluate_column,
    )
    import jax.numpy as jnp
    from eos5_column_reference_v2 import exact, functions, finite_energy
    from eos5_increment_column_v1 import conjugates
    from eos5_crossing_aware_ode_v1 import integrate as localized_ode

    mp.mp.dps = 80
    expression = checked(SPEC["eos"]).read_text()
    G = functions(expression, SimpleNamespace(asarray=lambda x: x, maximum=max, sqrt=mp.sqrt, log=mp.log))
    F = functions(expression, np)
    for name in F:
        if name == "rho0" or (name.startswith("v") and name[1:].isdigit()):
            F[name] = L(F[name])
    settings = load(SPEC["historical_parent"])["response_settings"]
    dt, tr = map(float, (settings["dt_mom"], settings["dt_tracer"]))
    rho = L(settings["rho_0"])
    paired = load(SPEC["paired_boundary"])
    exchange = load(SPEC["exchange"])
    check(
        paired["paired_eddy_exchange_verified"] and exchange["native_exchange_discriminator_verified"],
        "same admitted surface and conservative eddy inputs",
    )
    observed = arrays(paired["boundaries"])
    support = arrays(exchange["profiles"])
    shear = load(SPEC["prior_shear"])
    lag = arrays(shear["handoff"])["preceding_shear_squared"]
    fields = (
        "u",
        "v",
        "maskU",
        "maskV",
        "maskW",
        "tau",
        "dzt",
        "dzw",
        "zt",
        "zw",
        "tke",
        "Nsqr",
        "kbot",
        "area_t",
        "area_u",
        "area_v",
        "temp",
        "salt",
        "eke",
        "eke_diss_iw",
    )
    with np.load(checked(SPEC["archive"]), allow_pickle=False) as z:
        archive = {k: z[k] for k in fields}
    pair = ((29, 5), (30, 5))
    cols, _, _ = initial_state(archive, lag, pair, settings, 0.0)
    work, momentum = map_resolved_work(observed, archive, pair, cols, L(dt), rho)
    report["columns"] = []
    for i, c in enumerate(cols):
        k = int(archive["kbot"][pair[i]]) - 1
        label = ("west", "east")[i]
        report["stage"] = "forced tracer root " + label
        save()
        fields = np.stack((observed["tracer_open_T"][i, k:], observed["tracer_open_S"][i, k:]))
        surface = np.array([observed["tracer_open_surface_T"][i], observed["tracer_open_surface_S"][i]])
        eddy = observed["eddy_stock_comparison_active_rate"][i, k:]
        earlier_eddy = observed["eddy_stock_comparison_paired"][i, k:].astype(L) + L(dt) * eddy.astype(L)
        extra = observed["TKE_open_K_diss_bot"][i, k:] - observed["TKE_open_P_diss_adv"][i, k:]
        extra[-1] += observed["TKE_open_forc_tke_surface"][i] / c.width[-1]
        col = replace(
            c,
            high=fields,
            low=np.zeros_like(fields),
            energy=observed["TKE_open_energy"][i, k:],
            stratification=support[f"column{i}_stratification"],
            eddy_energy=earlier_eddy,
            eddy_loss_rate=eddy,
            surface_tracer_flux=surface,
            external_tke_rate=extra,
        )
        nu = _viscosity(col.energy, col.stratification, col.thickness, settings)
        hint = _tracer_guesses((col,), (nu,), settings)[0]
        if i == 0:
            cached = load(SPEC["previous_failed_audit"])
            check(
                cached["physical_roots"] == 1 and "full-lawRHSbudget" in cached["error"],
                "retain the original accepted western root and failed full-duration RK45",
            )
            host = arrays(SPEC["western_input"])
            state = arrays(SPEC["western_root"])
            check(
                np.array_equal(host["high"], col.high)
                and np.array_equal(host["surface_tracer_flux"], surface)
                and np.array_equal(host["energy"], col.energy),
                "reused western root uses the same audited physical inputs",
            )
            live = {
                key: jnp.asarray(value)
                for key, value in host.items()
                if key not in ("resolved_face_loss_J", "resolved_face_roundoff_J")
            }
            live.update(mu=jnp.asarray(state["input_mu"]), kh=jnp.asarray(state["input_kh"]))
            weights = np.asarray(rho * L(c.area) * host["width"].astype(L) * L(tr), dtype=float)
            q = jnp.zeros(2 * len(col.energy) - 1)
            output, (accepted, trace) = jax.jit(lambda x: _evaluate_column(x, live, weights))(q)
            check(
                bool(accepted)
                and same(output["end"], state["end"])
                and abs(L(output["work"]) - L(state["work"])) <= L(".01")
                and np.max(abs(np.asarray(output["residual"]))) <= 1e-13,
                "reused western physical branch at the accepted root",
            )
            result = dict(
                inputs=host,
                output=state,
                event={k: np.asarray(v) for k, v in trace.items()},
                clock=(dt, tr),
                eddy_energy=col.eddy_energy.astype(L) - L(dt) * host["eke_rate"].astype(L),
            )
        else:
            result = _solve_column(col, (dt, tr), settings, work[i][None, :], momentum, i, hint)
            report["physical_roots"] += 1
            check(
                len(result["trials"]) <= 16 and np.max(abs(result["output"]["residual"])) <= 1e-13,
                "original branch and implicit root criteria",
            )
        report["columns"].append(
            dict(
                side=label,
                root=snapshot("root", result["output"]),
                inputs=snapshot("inputs", result["inputs"]),
                audit=audit_forced(result, col, observed, i, settings),
            )
        )
        jax.clear_caches()
    check(report["physical_roots"] == 1, "the western root was reused and only the eastern root was solved")
    report.update(status="verified", stage="complete", forced_tracer_columns_verified=True, native_steps=0)
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "physical_roots", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
