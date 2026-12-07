"""Apply the retained signed turbulence transport while vertical mixing and dissipation evolve."""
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
STEM = "eos5-embedded-transport-funded-column-v1"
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
    expected_eddy = original_snapshot["eddy_stock_comparison_paired"][i, -n:]
    check(
        abs(np.dot(stock_weight, result["eddy_energy"] - expected_eddy.astype(L))) <= L(".01"),
        "the same physical eddy debit is consumed exactly once",
    )
    carried = state["end"].astype(L)
    check(np.all(carried > 0), "the retained native transport and vertical work leave positive turbulence")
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
    from types import SimpleNamespace
    from benchmarks.ad_demos.prepared_pair import Column, _solve_column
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
    failure = load(SPEC["rejected_candidate"])
    second = load(SPEC["native_sources"])
    continuation = load(SPEC["transport_decision"])
    check(
        failure["checks"][-1]["name"] == "retaining the actual explicit advection leaves positive turbulence"
        and not failure["checks"][-1]["passed"],
        "preserve the rejected end-of-step transport",
    )
    metadata = arrays(continuation["accepted_state"])
    observed = arrays(second["boundaries"])
    host = arrays(failure["west_input"])
    rejected = arrays(failure["west_state"])
    owner_work = arrays(failure["owner_work"])
    x, y = cell = 29, 5
    length = len(host["h"])
    w = host["width"].astype(L)
    weights = rho * L(metadata["area_t"][cell]) * w
    ab = L(settings["AB_eps"])
    advective_tendency = (L("1.5") + ab) * observed["TKE_close_advection"][0, -length:].astype(L) - (
        L(".5") + ab
    ) * observed["TKE_open_prior_advection"][0, -length:].astype(L)
    transport = L(tr) * advective_tendency
    funded_rate = transport / L(dt)
    check(np.min(rejected["end"].astype(L) + transport) <= 0.0, "localize the original nonpositive layer")

    full_faces = sorted(
        {face for a, b in ((29, 5), (30, 5)) for face in (("u", a - 1, b), ("u", a, b), ("v", a, b - 1), ("v", a, b))}
    )
    faces = [f for f in full_faces if np.any(metadata["mask" + f[0].upper()][f[1:]])]
    phases = owner_work["phase_face_rate"]
    friction = np.zeros((len(phases), length), dtype=L)
    for i, (axis, a, b) in enumerate(faces):
        owners = ((a, b), (a + 1, b) if axis == "u" else (a, b + 1))
        if cell in owners:
            friction += L(metadata["area_" + axis][a, b]) / (2 * L(metadata["area_t"][cell])) * phases[:, i, -length:]
    old_external = host["external_tke_rate"].astype(L)
    old_schedule = friction + host["eke_rate"].astype(L) + old_external
    check(
        np.allclose(old_schedule, host["source_schedule"], rtol=500 * np.finfo(float).eps, atol=1e-25),
        "independently retained face phases reproduce the rejected physical sources",
    )
    check(
        np.all(old_schedule + funded_rate > 0), "the same signed transport fits the available production in every phase"
    )
    combined_external = np.asarray(old_external + funded_rate, dtype=float)
    check(
        abs(np.dot(weights, (combined_external.astype(L) - old_external) * L(dt) - transport)) <= L(".01"),
        "the original signed tracer-clock transport enters the momentum-clock budget once",
    )
    opening_eddy = observed["eddy_stock_comparison_paired"][0, -length:].astype(L) + (
        L(dt) * observed["eddy_stock_comparison_active_rate"][0, -length:].astype(L)
    )
    column = Column(
        host["high"],
        host["low"],
        host["energy"],
        rejected["Nold"],
        host["preceding_shear"],
        opening_eddy,
        observed["eddy_stock_comparison_active_rate"][0, -length:],
        host["h"],
        host["d"],
        host["width"],
        host["pressure"],
        host["bg"],
        float(metadata["area_t"][cell]),
        host["surface_tracer_flux"],
        combined_external,
    )
    work_budget = dict(
        shear=(host["outgoing_shear"],),
        assigned=(host["resolved_face_loss_J"],),
        bounds=(host["resolved_face_roundoff_J"],),
    )
    report["stage"] = "western vertical root with funded explicit transport"
    save()
    result = _solve_column(
        column, (dt, tr), settings, friction, work_budget, 0, (rejected["input_mu"], rejected["input_kh"])
    )
    report.update(
        physical_roots=1,
        resolved_input=snapshot("transport-funded-input", result["inputs"]),
        resolved_root=snapshot("transport-funded-root", result["output"]),
        resolved_trace=snapshot("transport-funded-events", result["event"]),
    )
    save()
    check(
        len(result["trials"]) <= 16 and np.max(abs(result["output"]["residual"])) <= 1e-13,
        "unchanged implicit root acceptance",
    )
    audit = audit_forced(result, column, observed, 0, settings)
    report.update(
        status="verified",
        stage="complete",
        funded_west_column_verified=True,
        native_steps=0,
        audit=audit,
        native_transport_work_J=float(np.dot(weights, transport)),
        original_minimum_after_transport=float(np.min(rejected["end"].astype(L) + transport)),
        corrected_minimum=float(np.min(result["output"]["end"])),
        scope="The native signed Adams-Bashforth transport is distributed uniformly over the western vertical solve while keeping its integral, wind, donor debit, surface forcing and all eight friction phases fixed. This separate research split satisfies the original independent gates in the failed column. Shared friction feedback and the second live step remain open.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "physical_roots", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
