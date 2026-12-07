"""Test the signed physical mixing response at matched time after halving both clocks."""
from pathlib import Path
import ast
from functools import partial
from dataclasses import replace
import hashlib
import json
import os
import sys
import time
import traceback
import types

import numpy as np

os.environ["JAX_PLATFORMS"] = "cpu"
B = Path(__file__).resolve().parent
STEM = "eos5-shared-pair-refinement-v2"
SP = B / (STEM + "-specification.json")
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(SP.read_text())
L = np.longdouble
report = dict(
    status="running",
    stage="admission",
    checks=[],
    cases={},
    physical_roots=0,
    momentum_stages=0,
    full_law_ODEs=0,
    MP_event_references=0,
    MP_event_exponentials=0,
    MP_CN_solves=0,
    pressure_integrals=0,
    MP_work_density_evaluations=0,
)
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


def independent_audit(result, c, settings, auditor, G, F, pe, offset):
    o, host, trace = (result[k] for k in ("output", "inputs", "event"))
    dt, tr = result["clock"]
    before = dict(
        high=c.high,
        low=c.low,
        energy=c.energy,
        EKE=c.eddy_energy,
        elapsed_source=np.asarray(offset[0]),
        elapsed_tracer=np.asarray(offset[1]),
    )
    entry = {
        "accepted": snapshot("physical-root", o),
        "accepted_event": snapshot("events", trace),
        "trials": result["trials"],
    }
    for method in ("DOP853", "RK45"):
        current = c.energy
        for phase, rate in enumerate(host["source_schedule"]):
            count = len(host["source_schedule"])
            phase_host = dict(
                host, energy=current, dt_mom=np.asarray(dt / count), dt_tracer=np.asarray(tr / count), eke_rate=rate
            )
            phase_out = dict(o, fraction=o["phase_fractions"][phase])
            independent, _ = (bounded_rk45 if method == "RK45" else preceding_ode)(
                phase_host, phase_out, method, 6000, lagged_shear=c.preceding_shear
            )
            report["full_law_ODEs"] += 1
            prefix = "" if count == 1 else f"phase{phase}_"
            check(
                all(same(trace[prefix + f], v) for f, v in independent.items()),
                "original independent physical ODE " + method,
            )
            current = independent["end"]
    carry = auditor(
        entry,
        o,
        trace,
        host,
        before,
        dict(settings, dt_mom=dt, dt_tracer=tr),
        dict(area_t=c.area),
        G,
        F,
        report,
        check,
        save,
        snapshot,
        arrays,
        pe,
        label,
    )
    check(
        np.array_equal(carry["EKE"], result["eddy_energy"])
        and float(carry["elapsed_source"]) == dt + offset[0]
        and float(carry["elapsed_tracer"]) == tr + offset[1]
        and len(result["trials"]) <= 16,
        "finite eddy, original root cap, and both carried clocks",
    )
    return entry, carry


try:
    checked(SPEC["producer"])
    for dep in SPEC["sources"]:
        checked(dep)
    cfg = checked(SPEC["configuration"])
    fn = next(n for n in ast.parse(cfg.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "configure")
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(cfg), "exec"), globals())
    sys.path.insert(0, SPEC["worktree"])
    configure("cpu")
    sys.path.insert(0, SPEC["mpmath_path"])
    import mpmath as mp
    from benchmarks.ad_demos.prepared_pair import Column, Side, WetFace, solve
    from eos5_column_reference_v2 import functions
    from eos5_staged_scheduled_audit_v1 import audit_column as scheduled_audit
    from eos5_staged_column_audit_v2 import audit_column
    from eos5_preceding_shear_reference_v2 import reference_mapping
    from eos5_preceding_shear_ode_v1 import integrate as preceding_ode

    mp.mp.dps = 80
    half_audit = types.FunctionType(
        audit_column.__code__, dict(audit_column.__globals__, reference_mapping=reference_mapping)
    )
    text = checked(SPEC["EOS_source"]).read_text()
    G = functions(text, types.SimpleNamespace(asarray=lambda x: x, sqrt=mp.sqrt, log=mp.log, maximum=max))
    F = functions(text, np)
    for key in F:
        if key == "rho0" or (key.startswith("v") and key[1:].isdigit()):
            F[key] = L(F[key])
    settings = load(SPEC["historical_parent"])["response_settings"]
    frozen = load(SPEC["prior_shear"])
    check(frozen["native_friction_handoff_verified"], "initial preceding shear independently resolved")
    past_shear = arrays(frozen["handoff"])["preceding_shear_squared"]
    indices = ((29, 5), (30, 5))
    pe = SPEC["PE_recovery_bound_J"]
    names = (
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
        archive = {k: z[k] for k in names}

    import jax
    from scipy.integrate import solve_ivp

    rk_result = load(SPEC["RK45_step_probe"])
    check(rk_result["bounded_independent_RK45_verified"], "saved independent quadrature converges with step caps")
    bounded_rk45 = types.FunctionType(
        preceding_ode.__code__,
        dict(preceding_ode.__globals__, solve_ivp=partial(solve_ivp, max_step=1 / 256)),
        argdefs=preceding_ode.__defaults__,
        closure=preceding_ode.__closure__,
    )
    from eos5_pair_observation_v1 import scalar, endpoints, face_loss, hull_error, mixing_witnesses, thermodynamics

    coarse_first = load(SPEC["first_interval"])
    coarse_last = load(SPEC["second_interval"])
    original = load(SPEC["original_time"])
    observer = load(SPEC["observed_coarse"])
    check(
        coarse_first["paired_entry_verified"]
        and coarse_last["two_corrected_intervals_verified"]
        and observer["observation_bound_verified"],
        "original admitted coarse trajectories and observer bounds",
    )
    eos = thermodynamics(text)
    limit = mp.mpf(SPEC["witness_limit_J"])
    four_steps = {}
    two_steps = {}
    signed_native = {}
    steps = (450.0, 21600.0)
    metrics = (
        "mixing_work_J",
        "dissipation_J",
        "friction_credit_J",
        "finite_enthalpy_change_J",
        "nonlinear_pressure_conversion_J",
        "physical_TKE_final_J",
    )
    report["refined_east_witnesses"] = 0

    def totals(states):
        return {
            key: (L(states[-1][key]) if key == "physical_TKE_final_J" else sum(L(r[key]) for r in states))
            for key in metrics
        }

    for beta in (0.0, 0.001):
        key = str(beta)
        columns, faces, order = initial_state(archive, past_shear, indices, settings, beta)
        report["cases"][key] = case = dict(intervals=[], comparisons={})
        elapsed = (0.0, 0.0)
        density = mp.iv.mpf(0)
        eastern = []
        for k in range(1, 5):
            report.update(stage="fresh half-size corrected interval", beta=beta, refined_interval=k)
            save()
            pair = solve(columns, faces, settings, *steps)
            report["momentum_stages"] += 2
            report["physical_roots"] += 4
            recording = dict(phases={}, physical_budgets={})
            case["intervals"].append(recording)
            for phase, auditor, work in (
                ("predictor", half_audit, pair["early_work"]),
                ("corrected", scheduled_audit, pair["full_work"]),
            ):
                report["stage"] = "independent half-size " + phase
                recorded = []
                endpoints_now = []
                total = L(0)
                for side, c, state in zip(("west", "east"), columns, pair[phase]):
                    label = f"{key}-half{k}-{phase}-{side}"
                    entry, carry = independent_audit(state, c, settings, auditor, G, F, pe, elapsed)
                    width = L(settings["rho_0"]) * L(c.area) * c.width.astype(L)
                    total += np.dot(
                        width,
                        carry["energy"].astype(L)
                        - c.energy.astype(L)
                        + carry["EKE"].astype(L)
                        - c.eddy_energy.astype(L),
                    )
                    total += (
                        L(entry["dissipation_J"])
                        - L(entry["nonlinear_pressure_conversion_J"])
                        + L(entry["finite_enthalpy_change_J"])
                    )
                    recorded.append(entry)
                    endpoints_now.append(carry)
                defect = total - work["union"] + work["exterior"]
                check(abs(defect) <= 2 * L(pe), "original energy closure for both live columns")
                recording["phases"][phase] = recorded
                recording["physical_budgets"][phase] = dict(residual_J=float(defect), bound_J=2 * pe)
                save()

            final_vel = pair["full_work"]["velocity"]
            east = columns[1]
            assigned = sum(
                face_loss(f.velocity, u, f.thickness, f.area, settings["rho_0"]) / 2
                for f, u in zip(faces, final_vel)
                if any(s.column == 1 for s in f.sides)
            )
            geom = dict(
                rho=settings["rho_0"],
                gravity=settings["grav"],
                area=east.area,
                dt_mom=steps[0],
                dt_tracer=steps[1],
                h=east.thickness,
                d=east.spacing,
                width=east.width,
                pressure=east.pressure,
            )
            opening = dict(high=east.high, low=east.low, energy=east.energy, EKE=east.eddy_energy)
            east_ledger = recorded[1]
            end_east = endpoints_now[1]
            expected = pair["corrected"][1]["output"]
            values, energy = mixing_witnesses(eos, geom, opening, end_east, expected, east_ledger, assigned)
            errors = {f: hull_error(v, east_ledger["mixing_work_J"]) for f, v in values.items()}
            check(
                hull_error(assigned, east_ledger["friction_credit_J"]) <= limit
                and hull_error(energy, east_ledger["finite_enthalpy_change_J"]) <= limit
                and max(errors.values()) <= limit,
                "retained independent precision for each realised finer work, pressure and turbulence ledger",
            )
            report["refined_east_witnesses"] += 1
            density += values["density"]
            eastern.append(east_ledger)
            recording["east_observation"] = dict(
                discrepancies_J={f: str(v) for f, v in errors.items()},
                work_interval_J=list(map(str, endpoints(values["density"]))),
            )
            recording["velocities"] = snapshot(
                "final-face-velocities", {f"{axis}-{x}-{y}": u for (axis, x, y), u in zip(order, final_vel)}
            )
            columns = [
                replace(
                    c,
                    high=out["high"],
                    low=out["low"],
                    energy=out["energy"],
                    eddy_energy=out["EKE"],
                    preceding_shear=out["preceding_shear"],
                    stratification=r["output"]["Nnew"],
                )
                for c, out, r in zip(columns, endpoints_now, pair["corrected"])
            ]
            faces = [replace(f, velocity=u) for f, u in zip(faces, final_vel)]
            elapsed = tuple(a + b for a, b in zip(elapsed, steps))
            check(
                elapsed == (steps[0] * k, steps[1] * k)
                and all(
                    float(e["elapsed_source"]) == elapsed[0] and float(e["elapsed_tracer"]) == elapsed[1]
                    for e in endpoints_now
                ),
                "physical clocks and complete fine handoff",
            )
            save()
            if k == 2:
                two_steps[key] = (totals(eastern), density)
            jax.clear_caches()
        four_steps[key] = (totals(eastern), density)

    coarse_east = {
        key: [r["cases"][key]["phases"]["corrected"][1] for r in (coarse_first, coarse_last)]
        for key in ("0.0", "0.001")
    }
    frozen = load(SPEC["original_budget"])
    budget = mp.mpf(observer["one_percent_budget_J"])
    allowance = mp.mpf(observer["combined_work_allowance_J"])
    report["stage"] = "matched-time comparisons"
    report["horizons"] = {}
    for count, fine in ((1, two_steps), (2, four_steps)):
        coarse = {k: totals(v[:count]) for k, v in coarse_east.items()}
        differences = {key: {f: fine[key][0][f] - coarse[key][f] for f in metrics} for key in coarse}
        admitted = all(
            abs(v) + count * 3 * L(pe) <= L(frozen["allocation_budget_J"])
            for group in differences.values()
            for v in group.values()
        )
        check(admitted, "original allocation scale and recovery allowance at matched time")
        native_coarse = coarse["0.001"]["mixing_work_J"] - coarse["0.0"]["mixing_work_J"]
        interval = fine["0.001"][1] - fine["0.0"][1]
        fine_margin = hull_error(interval, native_coarse)
        coarse_iv = (
            scalar(native_coarse)
            if count == 1
            else mp.iv.mpf([mp.mpf(x) for x in observer["coarse_effect_interval_J"]])
        )
        observed_bounds = endpoints(interval - coarse_iv)
        worst = max(map(abs, observed_bounds))
        result = dict(
            allocations_J={k: {f: float(v) for f, v in vals.items()} for k, vals in differences.items()},
            coarse_effect_J=float(native_coarse),
            fine_effect_interval_J=list(map(str, endpoints(interval))),
            interval_difference_J=list(map(str, observed_bounds)),
            density_observer_mismatch_upper_J=str(worst),
        )
        if count == 1:
            prev_limit = mp.mpf(str(original["verified"]["original_response_budget_J"]))
            prev_allowance = mp.mpf(str(original["verified"]["original_response_allowance_J"]))
            result.update(
                original_budget_J=str(prev_limit),
                original_allowance_J=str(prev_allowance),
                original_passed=bool(fine_margin + prev_allowance <= prev_limit),
                scope="Same corrected method at half clocks. The original independent one-interval result is retained separately.",
            )
        else:
            fine_native = fine["0.001"][0]["mixing_work_J"] - fine["0.0"][0]["mixing_work_J"]
            measured = abs(mp.mpf(str(fine_native - native_coarse)))
            result.update(
                fine_native_effect_J=float(fine_native),
                budget_J=str(budget),
                normalization_allowance_J=str(allowance),
                original_ceiling_extrapolation_J=str(12 * mp.mpf(str(pe))),
                passed=bool(measured + allowance <= budget and worst <= budget),
            )
        report["horizons"][str(count)] = result
        save()
    check(
        report["momentum_stages"] == 16
        and report["physical_roots"] == 32
        and report["refined_east_witnesses"] == 8
        and report["full_law_ODEs"] == 96,
        "bounded original physical work at the two refined horizons",
    )
    check(report["horizons"]["2"]["passed"], "time-refined signed response meets the predeclared one-percent target")
    report.update(
        status="verified",
        stage="complete",
        two_interval_refinement_verified=True,
        scope="Fixed-exterior positive western turbulence response at equal physical clocks. Independently certified observer and original per-root acceptance at every fine step. General coupled Veros support and trajectory derivatives remain separate.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "beta", "physical_roots", "momentum_stages", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
