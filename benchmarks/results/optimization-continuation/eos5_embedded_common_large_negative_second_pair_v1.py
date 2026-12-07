"""Verify the second prospective negative correction at its evolved native opening."""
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
STEM = "eos5-embedded-common-large-negative-second-pair-v1"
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
    count = len(host["source_schedule"])
    check(count == 8, "the corrected tracer solve receives eight actual work phases")
    for method in ("DOP853", "RK45"):
        initial = host["energy"]
        for phase, rates in enumerate(host["source_schedule"]):
            cfg = dict(
                host,
                energy=initial,
                dt_mom=np.asarray(float(dt) / count),
                dt_tracer=np.asarray(float(tr) / count),
                eke_rate=rates,
            )
            accepted = dict(state, fraction=state["phase_fractions"][phase])
            ode_values, info = localized_ode(cfg, accepted, method, 6000, lagged_shear=host["preceding_shear"])
            label = f"phase{phase}_"
            check(
                all(same(trace[label + k], value) for k, value in ode_values.items()),
                f"independent continuous turbulence on resolved work phase {phase+1}/{method}",
            )
            steps = int(trace[label + "segment_count"])
            expected_crossings = np.cumsum(trace[label + "segment_dt"][: steps - 1]) / float(cfg["dt_mom"])
            crossings = info["independent_crossings"]
            check(
                len(crossings) == len(expected_crossings)
                and np.allclose(crossings, expected_crossings, rtol=0, atol=1e-7),
                "original independent physical event positions",
            )
            initial = ode_values["end"]
    check(same(state["end"], initial), "same independent accumulated forced turbulence")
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
    expected_eddy = (original_snapshot["eddy_stock_comparison_paired"][i, -n:].astype(L)
                     + original_snapshot["eddy_stock_comparison_paired_low"][i, -n:].astype(L))
    check(
        abs(np.dot(stock_weight, result["eddy_energy"] - expected_eddy.astype(L))) <= L(".01"),
        "the same physical eddy debit is consumed exactly once",
    )
    carried = state["end"].astype(L)
    check(np.all(carried > 0), "the retained transport and corrected vertical work leave positive turbulence")
    return dict(
        work_J=float(independent),
        combined_energy_error_J=float(total),
        pressure_energy_error_J=float(exact(internal + surface) - actual_pe),
        minimum_turbulence_after_native_advection=float(np.min(carried)),
    )


def observe_face_owners(step, faces, order, archive, observed, pair, dt, rho):
    """Replace the legacy contribution on every updated face, including exterior owners."""
    coords = sorted({face for x, y in pair for face in (("u", x - 1, y), ("u", x, y), ("v", x, y - 1), ("v", x, y))})
    d = archive["dzw"].astype(L)
    n = len(d)
    owners = set()
    for axis, x, y in order:
        owners.update(((x, y), (x + 1, y) if axis == "u" else (x, y + 1)))
    cells = sorted(owners)
    contributions = np.zeros((len(cells), n), dtype=L)
    legacy = np.zeros_like(contributions)
    total_by_face = []
    powers_by_face = []

    def face_profile(f, values):
        return _face_viscosity(f, values, lambda side: side.exterior_viscosity)

    ordinary_viscosity = observed["friction_open_viscosity"].astype(L)
    for face, (axis, x, y) in zip(faces, order, strict=True):
        here = coords.index((axis, x, y))
        wet = archive["mask" + axis.upper()][x, y]
        bottom = int(np.flatnonzero(wet)[0])
        region = slice(bottom, -1)
        u0 = observed["friction_open_velocity"][here, wet].astype(L)
        u1 = observed["friction_close_velocity"][here, wet].astype(L)
        owner = ((x, y), (x + 1, y) if axis == "u" else (x, y + 1))
        nu = (ordinary_viscosity[owner[0]][region] + ordinary_viscosity[owner[1]][region]) / 2
        old_power = nu * np.diff(u0) * np.diff(u1) / d[region] ** 2
        for xv, yv in owner:
            owner_area = L(archive["area_t"][xv, yv])
            factor = (
                L(archive["dxu"][x]) / (2 * L(archive["dxt"][xv])) if axis == "u" else L(face.area) / (2 * owner_area)
            )
            legacy[cells.index((xv, yv)), region] += factor * old_power

    moving = faces
    duration = L(dt) / 8
    viscosities = zip(*map(_forecast_viscosity, step["forecast"]), strict=True)
    for phase, (stage, profiles) in enumerate(zip(step["work_windows"], viscosities, strict=True)):
        endpoints = stage["velocity"]
        face_rates = []
        total = L(0)
        for face, (axis, x, y), velocity in zip(moving, order, endpoints, strict=True):
            a = face.velocity.astype(L)
            b = velocity.astype(L)
            k = n - len(a)
            region = slice(k, -1)
            nu = face_profile(face, profiles)
            old, new = np.diff(a) / d[region], np.diff(b) / d[region]
            power = nu * new * (old + new) / 2
            area = L(face.area)
            kinetic = np.dot(face.thickness.astype(L), (a - b) * (a + b) / 2) * rho * area
            flux = duration * rho * area * np.dot(d[region], power)
            check(abs(kinetic - flux) <= L(".01"), "independent kinetic work at each changed staggered face")
            total += flux
            face_rates.append(np.pad(power, (k, 1)))
            owners = ((x, y), (x + 1, y) if axis == "u" else (x, y + 1))
            for owner in owners:
                j = cells.index(owner)
                mask = archive["maskW"][owner][region]
                check(np.all(mask), "received face work belongs to an actual wet layer")
                contributions[j, region] += area / (2 * L(archive["area_t"][owner])) * power / 8
        check(abs(total - stage["union"]) <= L(".01"), "the owner work and native phase union agree")
        powers_by_face.append(np.stack(face_rates))
        total_by_face.append(total)
        moving = _carry_faces(moving, endpoints)

    w = d.copy()
    w[-1] /= 2
    assigned = []
    for i, cell in enumerate(cells):
        weights = rho * L(archive["area_t"][cell]) * w * L(dt)
        assigned.append(np.dot(weights, contributions[i]))
        if cell in pair:
            index = pair.index(cell)
            k = int(archive["kbot"][cell]) - 1
            before = observed["friction_close_credit"][index].astype(L)
            check(
                np.allclose(legacy[i], before, rtol=500 * np.finfo(float).eps, atol=1e-25),
                "every legacy face contribution in the prepared pair is explicitly removed",
            )
            check(
                abs(assigned[-1] - step["full_work"]["assigned"][index]) <= L(".01")
                and same(contributions[i, k:], np.mean(step["schedule"][index], axis=0)),
                "same layered work credited to prepared columns",
            )
    outside = sum(a for cell, a in zip(cells, assigned, strict=True) if cell not in pair)
    check(
        abs(outside - step["full_work"]["exterior"]) <= L(".01")
        and abs(sum(assigned) - sum(total_by_face)) <= L(".01"),
        "all work leaving the prepared pair is assigned once to exterior columns",
    )
    return dict(
        cells=np.asarray(cells),
        old_native_rate=legacy,
        native_replacement_rate=contributions,
        phase_face_rate=np.stack(powers_by_face),
        assigned_work_J=np.asarray(assigned),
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
    from benchmarks.ad_demos.prepared_pair import Column, Side, WetFace, solve_prospective
    from benchmarks.ad_demos.prepared_pair import _face_viscosity, _forecast_viscosity, _carry_faces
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
    column_trial = load(SPEC["column_trial"])
    check(column_trial["funded_west_column_verified"], "the failed western stock budget passes with unchanged distributed transport")
    restoring = load(SPEC["restoring_result"])
    sources = load(SPEC["native_sources"])
    pressure = load(SPEC["pressure_result"])
    continuation = load(SPEC["transport_decision"])
    check(
        restoring["usable_existing_surface_input"]
        and sources["compensated_second_signed_eddy_verified"]
        and pressure["independent_density_pressure_response_verified"]
        and pressure["existing_velocity_fields_adequate_at_measured_opening"],
        "use the measured second opening with its verified surface and pressure corrections",
    )
    observed = arrays(sources["boundaries"])
    carry = arrays(continuation["accepted_state"])
    corrected_first = load(SPEC["first_candidate"])
    previous = arrays(corrected_first["embedded_endpoints"])
    pair = ((29, 5), (30, 5))
    transported = arrays(continuation["next_opening"])
    opening = {
        key: np.stack([transported["prevertical_" + key][:, x, y] for x, y in pair], axis=1)
        for key in ("high", "low")
    }
    lag = np.zeros_like(carry["temp"][2:-2, 2:-2, :, 0])
    for i, (x, y) in enumerate(pair):
        k = int(carry["kbot"][x, y]) - 1
        lag[x - 2, y - 2, k:] = previous[f"column{i}_shear"]
    archive = carry
    cols, faces, order = initial_state(archive, lag, pair, settings, 0.0)
    for i, (face, (axis, x, y)) in enumerate(zip(faces, order, strict=True)):
        lower = len(archive["dzt"]) - len(face.velocity)
        owners = ((x, y), (x + 1, y) if axis == "u" else (x, y + 1))
        sides = tuple(
            side
            if side.column is not None
            else replace(side, exterior_viscosity=observed["friction_open_viscosity"][owner][lower:-1].copy())
            for side, owner in zip(face.sides, owners, strict=True)
        )
        faces[i] = replace(face, sides=sides)

    report["columns"] = []
    measured_columns = []
    for i, c in enumerate(cols):
        x, y = pair[i]
        k = int(archive["kbot"][x, y]) - 1
        high, low = (opening[key][:, i, k:] for key in ("high", "low"))
        T, S = [[exact(a) + exact(b) for a, b in zip(u, v, strict=True)] for u, v in zip(high, low, strict=True)]
        N = []
        for j, p in enumerate(c.pressure[:-1]):
            depth = exact(p)
            delta = G["gsw_rho"](S[j + 1], T[j + 1], depth) - G["gsw_rho"](S[j], T[j], depth)
            N.append(float(-exact(settings["grav"]) * delta / (exact(rho) * exact(c.spacing[j]))))
        N.append(N[-1])
        check(
            np.array_equal(c.preceding_shear, previous[f"column{i}_shear"]),
            "the new correction uses the accepted preceding face shear",
        )
        check(
            np.all(6.6 * np.asarray(N) > 1e-11), "the second native prevertical tracers admit the same stable closure"
        )
        surface = np.asarray(restoring["columns"][i]["binary64_surface"])
        eddy = observed["eddy_stock_comparison_active_rate"][i, k:]
        earlier_eddy = (observed["eddy_stock_comparison_paired"][i, k:].astype(L)
                        + observed["eddy_stock_comparison_paired_low"][i, k:].astype(L) + L(dt) * eddy.astype(L))
        extra = observed["TKE_open_K_diss_bot"][i, k:] - observed["TKE_open_P_diss_adv"][i, k:]
        extra[-1] += observed["TKE_open_forc_tke_surface"][i] / c.width[-1]
        native_transport = L(tr) * (
            (L("1.5") + L(settings["AB_eps"])) * observed["TKE_close_advection"][i, k:].astype(L)
            - (L(".5") + L(settings["AB_eps"])) * observed["TKE_open_prior_advection"][i, k:].astype(L)
        )
        combined = np.asarray(extra.astype(L) + native_transport / L(dt), dtype=float)
        weights = rho * L(c.area) * c.width.astype(L)
        check(
            abs(np.dot(weights, L(dt) * (combined.astype(L) - extra.astype(L)) - native_transport)) <= L(".01"),
            "exact measured tracer-clock transport enters the momentum-clock work once",
        )
        extra = combined

        measured_columns.append(
            replace(
                c,
                high=high,
                low=low,
                energy=observed["TKE_open_energy"][i, k:],
                stratification=np.asarray(N),
                eddy_energy=earlier_eddy,
                eddy_loss_rate=eddy,
                surface_tracer_flux=surface,
                external_tke_rate=extra,
            )
        )
        check(
            np.array_equal(high, np.stack((observed["tracer_open_T"][i, k:], observed["tracer_open_S"][i, k:]))),
            "the two-part candidate starts at the exact observed high tracer fields",
        )
    coordinates = sorted(
        {
            face
            for x, y in pair
            for face in (
                ("u", x - 1, y),
                ("u", x, y),
                ("v", x, y - 1),
                ("v", x, y),
            )
        }
    )
    for f, o in zip(faces, order, strict=True):
        u = observed["friction_open_velocity"][coordinates.index(o)]
        wet = archive["mask" + o[0].upper()][o[1], o[2]]
        check(np.array_equal(u[wet], f.velocity), "exact real native opening for each staggered face")
    report["stage"] = "full prospective forced pair"
    save()
    step = solve_prospective(measured_columns, faces, settings, dt, tr)
    report["physical_roots"] = sum(map(len, step["leads"])) + len(step["forecast"]) + len(step["corrected"])
    report["momentum_stages"] = len(step["lead_work"]) + 1 + len(step["work_windows"])
    check(
        report["physical_roots"] == 10 and report["momentum_stages"] == 12,
        "bounded actual short forecasts, corrected momentum and tracer roots",
    )
    loss = np.zeros(2, dtype=L)
    exterior = L(0)
    for before, after in zip(faces, step["faces"], strict=True):
        u, v = (w.velocity.astype(L) for w in (before, after))
        weights = rho * L(before.area) * before.thickness.astype(L)
        independent = np.dot(weights, (u - v) * (u + v) / 2)
        for side in before.sides:
            if side.column is not None:
                loss[side.column] += independent / 2
            else:
                exterior += independent / 2
    check(
        np.max(abs(loss - step["full_work"]["assigned"])) <= L(".01")
        and abs(exterior - step["full_work"]["exterior"]) <= L(".01"),
        "independent opening-to-closing kinetic loss matches applied work",
    )

    report["owner_work"] = snapshot(
        "resolved-work-per-owner", observe_face_owners(step, faces, order, archive, observed, pair, L(dt), rho)
    )
    report["embedded_endpoints"] = snapshot(
        "embedded-pair-state",
        {
            name: value
            for i, c in enumerate(step["columns"])
            for name, value in (
                (f"column{i}_high", c.high),
                (f"column{i}_low", c.low),
                (f"column{i}_turbulence", c.energy),
                (f"column{i}_eddies", c.eddy_energy),
                (f"column{i}_shear", c.preceding_shear),
            )
        },
    )
    report["momentum_output"] = snapshot(
        "replacement-velocities",
        {f"{axis}-{x}-{y}": f.velocity for (axis, x, y), f in zip(order, step["faces"], strict=True)},
    )
    report["stage"] = "independent forced pair checks"
    save()
    for i, (c, root, updated) in enumerate(zip(measured_columns, step["corrected"], step["columns"], strict=True)):
        label = ("west", "east")[i]
        report[f"{label}_input"] = snapshot(f"{label}-forced-corrected-input", root["inputs"])
        report[f"{label}_state"] = snapshot(f"{label}-forced-corrected-root", root["output"])
        report[f"{label}_trace"] = snapshot(f"{label}-forced-corrected-events", root["event"])
    save()
    for i, (c, root, updated) in enumerate(zip(measured_columns, step["corrected"], step["columns"], strict=True)):
        label = ("west", "east")[i]
        check(
            len(root["trials"]) <= 16 and np.max(abs(root["output"]["residual"])) <= 1e-13,
            "unchanged implicit root acceptance of corrected native forcing",
        )
        audit = audit_forced(root, c, observed, i, settings)
        check(
            np.array_equal(updated.eddy_energy, root["eddy_energy"])
            and np.array_equal(updated.energy, root["output"]["end"]),
            "the prepared step carries its exact corrected stock",
        )
        report["columns"].append(dict(side=label, audit=audit))
    zero = load(SPEC["unperturbed_pair"])
    check(zero["second_transport_funded_pair_verified"], "the independently accepted unperturbed mixing reference")
    effects = {}
    for reference, sample in zip(zero["columns"], report["columns"], strict=True):
        check(reference["side"] == sample["side"], "same original second-interval work observation")
        baseline = reference["audit"]["work_J"]
        effect = sample["audit"]["work_J"] - baseline
        if SPEC["control"] == 0:
            check(abs(effect) <= .01, "the same compensation recovers the original second zero-control work")
        else:
            check(abs(effect) > max(.01, 500*np.finfo(float).eps*abs(baseline)), "resolved second-interval work")
        effects[sample["side"]] = effect
    report.update(
        status="verified", stage="complete", second_transport_funded_pair_verified=True,
        second_common_prospective_pair_verified=True, native_steps=0, mixing_work_change_J=effects,
        scope="The negative control produces independently verified work in its evolved second prospective "
              "pair. It uses the same transport timing as the unperturbed second pair. The actual native "
              "second state and centered response remain open.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "physical_roots", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
