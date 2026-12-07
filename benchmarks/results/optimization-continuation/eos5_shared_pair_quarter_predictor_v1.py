"""Test prospective shared momentum work from three causal quarter-step predictions."""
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
STEM = "eos5-shared-pair-quarter-predictor-v1"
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

    from benchmarks.ad_demos.prepared_pair import _face_work, _solve_column, _viscosity

    reference = load(SPEC["diagnosis"])
    check(reference["positive_time_miss_localized"], "retained independently located finer work response")
    steps = (225.0, 10800.0)
    rho = settings["rho_0"]
    for beta in (0.0, 0.001):
        key = str(beta)
        report.update(stage="initial", beta=beta)
        columns, faces, order = initial_state(archive, past_shear, indices, settings, beta)
        opening_columns, opening_faces = columns, faces
        shared = order.index(("u", 29, 5))
        viscosity = [tuple(_viscosity(c.energy, c.stratification, c.thickness, settings) for c in columns)]
        elapsed = (0.0, 0.0)
        report["cases"][key] = case = dict(quarters=[])
        for quarter in (1, 2, 3):
            report.update(stage="forward quarter", quarter=quarter)
            base_mu = viscosity[-1]
            work = _face_work(columns, faces, base_mu, steps[0], rho)
            report["momentum_stages"] += 1
            label = f"{key}-quarter{quarter}"
            entry = dict(
                columns=[],
                velocities=snapshot(
                    "face-velocities", {f"{a}-{x}-{y}": u for (a, x, y), u in zip(order, work["velocity"])}
                ),
            )
            case["quarters"].append(entry)
            change = L(0)
            carried = []
            for i, c in enumerate(columns):
                label = f"{key}-quarter{quarter}-" + ("west", "east")[i]
                raw = settings["c_k"] * c.energy * np.sqrt(2 / c.stratification)
                Pr = np.clip(6.6 * c.stratification / np.maximum(c.preceding_shear, 1e-12), 1, 10)
                kh = np.maximum(c.background, raw / Pr)
                kh[-1] = 0
                state = _solve_column(c, steps, settings, work["rates"][i][None, :], work, i, (base_mu[i], kh))
                report["physical_roots"] += 1
                exact_inputs = snapshot("solver-inputs", state["inputs"])
                physical, car = independent_audit(state, c, settings, half_audit, G, F, pe, elapsed)
                physical["solver_inputs"] = exact_inputs
                weights = L(rho) * L(c.area) * c.width.astype(L)
                change += np.dot(
                    weights,
                    car["energy"].astype(L) - c.energy.astype(L) + car["EKE"].astype(L) - c.eddy_energy.astype(L),
                )
                change += (
                    L(physical["dissipation_J"])
                    - L(physical["nonlinear_pressure_conversion_J"])
                    + L(physical["finite_enthalpy_change_J"])
                )
                next_column = replace(
                    c,
                    high=car["high"],
                    low=car["low"],
                    energy=car["energy"],
                    eddy_energy=car["EKE"],
                    preceding_shear=car["preceding_shear"],
                    stratification=state["output"]["Nnew"],
                )
                carried.append(next_column)
                entry["columns"].append(physical)
                save()
            defect = change - work["union"] + work["exterior"]
            check(abs(defect) <= 2 * L(pe), "original paired energy balance in causal predictor")
            elapsed = tuple(a + b for a, b in zip(elapsed, steps))
            check(elapsed == (quarter * 225.0, quarter * 10800.0), "strictly chronological predictor clocks")
            columns = carried
            faces = [replace(f, velocity=u) for f, u in zip(faces, work["velocity"])]
            viscosity.append(tuple(_viscosity(c.energy, c.stratification, c.thickness, settings) for c in columns))
            entry["budget_J"] = float(defect)
            label = f"{key}-quarter{quarter}"
            entry["viscosity"] = snapshot("predicted-viscosity", dict(west=viscosity[-1][0], east=viscosity[-1][1]))
            save()
        check(elapsed == (675.0, 32400.0) and len(viscosity) == 4, "four wholly causal viscosity samples")
        report["stage"] = "full momentum admission"
        mean = tuple(np.mean(np.stack(samples), axis=0) for samples in zip(*viscosity))
        full = _face_work(opening_columns, opening_faces, mean, 900.0, rho)
        report["momentum_stages"] += 1
        early = load(SPEC["original_causal_half"][key])
        check(early["shared_face_work_verified"], "original early work available without changing its timing")
        early_rates = tuple(arrays(c["handoff"])["friction_rate"].astype(L) for c in early["columns"])
        later = [2 * b - a for a, b in zip(early_rates, full["rates"])]
        label = f"{key}-full"
        case["full"] = dict(
            east_credit_J=float(full["assigned"][1]),
            union_J=float(full["union"]),
            exterior_J=float(full["exterior"]),
            early=snapshot("early-source", dict(west=early_rates[0], east=early_rates[1])),
            work=snapshot("full-source", dict(west=full["rates"][0], east=full["rates"][1])),
            later=snapshot("later-source", dict(west=later[0], east=later[1])),
            full_viscosity=snapshot("mean-viscosity", dict(west=mean[0], east=mean[1])),
            velocities=snapshot(
                "corrected-face-velocities", {f"{a}-{x}-{y}": u for (a, x, y), u in zip(order, full["velocity"])}
            ),
            diagnostics=snapshot(
                "work-diagnostics",
                dict(
                    west_shear=full["shear"][0],
                    east_shear=full["shear"][1],
                    assigned=full["assigned"],
                    bounds=full["bounds"],
                ),
            ),
            nonnegative_later_work=bool(all(np.all(v >= 0) for v in later)),
            minimum_later_rate_each_column=[float(np.min(v)) for v in later],
        )
        f = opening_faces[shared]
        share = face_loss(f.velocity, full["velocity"][shared], f.thickness, f.area, rho) / 2
        case["full"]["shared_east_credit_J"] = float(sum(endpoints(share)) / 2)
        check(case["full"]["nonnegative_later_work"], "all physical later work remains nonnegative")
    report["stage"] = "same-time work response"
    expected = reference["actual_signed"]["fine"][0]
    new = {}
    for field, target in (("east_credit_J", "east_momentum_credit_J"), ("shared_east_credit_J", "east_face_J")):
        directional = L(report["cases"]["0.001"]["full"][field]) - L(report["cases"]["0.0"]["full"][field])
        truth = L(expected[target])
        miss = abs(directional - truth)
        enough = miss + 6 * L(".01") <= L(".01") * abs(truth)
        new[field] = dict(
            effect_J=float(directional),
            fine_effect_J=float(truth),
            miss_J=float(miss),
            miss_fraction=float(miss / abs(truth)),
            passed=bool(enough),
        )
    report["positive_work_response"] = new
    check(
        report["momentum_stages"] == 8 and report["physical_roots"] == 12 and report["full_law_ODEs"] == 24,
        "bounded causal predictor only",
    )
    check(all(v["passed"] for v in new.values()), "original fine shared and allocated work contrast within one percent")
    report.update(
        status="verified",
        stage="complete",
        causal_quarter_work_verified=True,
        scope="A momentum-only prospective predictor at the first horizon. No fresh half- or full-interval corrected tracer solution was run.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "beta", "physical_roots", "momentum_stages", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
