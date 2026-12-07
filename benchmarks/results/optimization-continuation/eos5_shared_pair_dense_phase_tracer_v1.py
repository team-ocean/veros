"""Check signed tracer mixing with the smaller, independently generated mechanical work intervals."""
from pathlib import Path
import ast
from functools import partial
from dataclasses import replace
import hashlib
from inspect import getsource
import json
import os
import sys
import time
import traceback
import types

import numpy as np

os.environ["JAX_PLATFORMS"] = "cpu"
B = Path(__file__).resolve().parent
STEM = "eos5-shared-pair-dense-phase-tracer-v1"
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
            independent, stats = localized_ode(phase_host, phase_out, method, 6000, lagged_shear=c.preceding_shear)
            report["full_law_ODEs"] += 1
            prefix = "" if count == 1 else f"phase{phase}_"
            segments = int(trace[prefix + "segment_count"])
            partition = np.cumsum(trace[prefix + "segment_dt"][: segments - 1]) / float(phase_host["dt_mom"])
            checked_crossings = stats["independent_crossings"]
            check(
                len(partition) == len(checked_crossings)
                and np.allclose(partition, checked_crossings, rtol=0, atol=1e-7),
                "independently located phase transitions",
            )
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
    from eos5_crossing_aware_ode_v1 import integrate as localized_ode

    probe = load(SPEC["independent_crossing_probe"])
    check(probe["crossing_aware_independent_check_verified"], "both independent solvers pass both saved states")
    from eos5_pair_observation_v1 import scalar, endpoints, face_loss, hull_error, mixing_witnesses, thermodynamics

    from benchmarks.ad_demos.prepared_pair import _solve_column

    # The existing audit uses half phases. Give every new phase its own initial
    # energy, physical duration and independent moment, work and support checks.
    audit_text = getsource(scheduled_audit)
    updates = {
        "    for phase in range(2):": '    phase_count = len(host["source_schedule"])\n    for phase in range(phase_count):',
        'trace["phase0_end"]': 'trace[f"phase{phase - 1}_end"]',
        'dt_tracer=s["dt_tracer"] / 2': 'dt_tracer=s["dt_tracer"] / phase_count',
        'host["bg"], dt_mom / 2': 'host["bg"], dt_mom / phase_count',
        "duration = L(dt_mom) / 2": "duration = L(dt_mom) / phase_count",
        "phase_work = L(dt_tracer) / 2": "phase_work = L(dt_tracer) / phase_count",
    }
    for a, b in updates.items():
        assert audit_text.count(a) == 1, a
        audit_text = audit_text.replace(a, b)
    scope = dict(scheduled_audit.__globals__)
    exec(compile(audit_text, "independent_equal_phase_audit", "exec"), scope)
    phase_audit = scope["audit_column"]

    from benchmarks.ad_demos.prepared_pair import _face_work, _viscosity

    dense = load(SPEC["dense_work"])
    previous = load(SPEC["previous_tracer"])
    original = load(SPEC["original_budget"])["verified"]
    check(
        dense["dense_forecast_work_verified"]
        and dense["dense_arrival_improved"]
        and previous["conditional_integrated_phase_work_verified"],
        "causally sourced and independently measured work schedules",
    )
    eos = thermodynamics(text)
    bound = mp.mpf(".01")
    pe = SPEC["PE_recovery_bound_J"]
    rho = settings["rho_0"]
    report["work_observers"] = 0

    def advance(columns, faces, dt, offset, work, schedule, guesses, auditor, tag):
        global label
        physical = []
        carried = []
        total = L(0)
        for i, c in enumerate(columns):
            label = tag + "-" + ("west", "east")[i]
            solved = _solve_column(c, dt, settings, schedule[i], work, i, guesses[i])
            report["physical_roots"] += 1
            inputs = snapshot("solver-inputs", solved["inputs"])
            saved, dest = independent_audit(solved, c, settings, auditor, G, F, pe, offset)
            saved["solver_inputs"] = inputs
            weight = L(rho) * L(c.area) * c.width.astype(L)
            total += np.dot(
                weight, dest["energy"].astype(L) - c.energy.astype(L) + dest["EKE"].astype(L) - c.eddy_energy.astype(L)
            )
            total += (
                L(saved["dissipation_J"])
                - L(saved["nonlinear_pressure_conversion_J"])
                + L(saved["finite_enthalpy_change_J"])
            )
            physical.append(saved)
            carried.append(
                replace(
                    c,
                    high=dest["high"],
                    low=dest["low"],
                    energy=dest["energy"],
                    eddy_energy=dest["EKE"],
                    preceding_shear=dest["preceding_shear"],
                    stratification=solved["output"]["Nnew"],
                )
            )
            count = len(schedule[i])
            if count == 8:
                assigned = sum(
                    face_loss(f.velocity, u, f.thickness, f.area, rho) / 2
                    for f, u in zip(faces, work["velocity"])
                    if any(s.column == i for s in f.sides)
                )
                geom = dict(
                    rho=rho,
                    gravity=settings["grav"],
                    area=c.area,
                    dt_mom=dt[0],
                    dt_tracer=dt[1],
                    h=c.thickness,
                    d=c.spacing,
                    pressure=c.pressure,
                    width=c.width,
                )
                base = dict(high=c.high, low=c.low, energy=c.energy, EKE=c.eddy_energy)
                witness, enthalpy = mixing_witnesses(eos, geom, base, dest, solved["output"], saved, assigned)
                check(
                    hull_error(assigned, saved["friction_credit_J"]) <= bound
                    and hull_error(enthalpy, saved["finite_enthalpy_change_J"]) <= bound
                    and all(hull_error(x, saved["mixing_work_J"]) <= bound for x in witness.values()),
                    "original independent work limit for each resolved work state",
                )
                report["work_observers"] += 1
                saved["independent_density_work_interval_J"] = list(map(str, endpoints(witness["density"])))
        error = total - work["union"] + work["exterior"]
        check(abs(error) <= 2 * L(pe), "unchanged paired energy balance with exterior credit")
        return physical, carried, float(error)

    changes = {}
    for beta in (0.0, 0.001):
        key = str(beta)
        report["beta"] = key
        cold, initial_faces, order = initial_state(archive, past_shear, indices, settings, beta)
        report["cases"][key] = case = {}
        changes[key] = {}
        for resolution, plans in dense["cases"][key].items():
            cold_cols, faces = cold, initial_faces
            guesses = previous["cases"][key][resolution]
            case[resolution] = windows = []
            signal = mp.iv.mpf(0)
            total = L(0)
            for n, row in enumerate(plans):
                report.update(stage="resolved phase tracer", resolution=resolution, step=n + 1)
                save()
                events = arrays(row["work"])
                velocities = arrays(row["velocity"])
                interval = (float(events["dt_mom"]), float(events["dt_tracer"]))
                physical_end = tuple(velocities[f"{a}-{i}-{j}"] for (a, i, j) in order)
                forcing = tuple(events[side] for side in ("west", "east"))
                work = {k: events[k] for k in ("assigned", "bounds", "union", "exterior")}
                work.update(velocity=physical_end, shear=tuple(events[side + "_shear"] for side in ("west", "east")))
                anchors = [arrays(r["accepted"]) for r in guesses[n]["columns"]]
                hint = [(item["input_mu"], item["input_kh"]) for item in anchors]
                check(
                    all(v.shape[0] == 8 and np.all(v >= 0) for v in forcing),
                    "unchanged verified phases and nonnegative debit",
                )
                endpoints_now, cold_cols, error = advance(
                    cold_cols,
                    faces,
                    interval,
                    tuple(n * t for t in interval),
                    work,
                    forcing,
                    hint,
                    phase_audit,
                    f"{key}-{resolution}{n+1}",
                )
                faces = [replace(f, velocity=u) for f, u in zip(faces, physical_end)]
                windows.append(dict(columns=endpoints_now, pair_energy_defect_J=error, mechanical=row["work"]))
                signal += mp.iv.mpf([mp.mpf(x) for x in endpoints_now[1]["independent_density_work_interval_J"]])
                total += L(endpoints_now[1]["friction_credit_J"])
                save()
                jax.clear_caches()
            actual = arrays(windows[-1]["columns"][1]["endpoint"])
            check(
                float(actual["elapsed_source"]) == 900 and float(actual["elapsed_tracer"]) == 43200,
                "same frozen first physical window with complete carry",
            )
            changes[key][resolution] = (signal, total)
    signed_work = {r: changes["0.001"][r][0] - changes["0.0"][r][0] for r in ("coarse", "fine")}
    mechanics = {r: float(changes["0.001"][r][1] - changes["0.0"][r][1]) for r in ("coarse", "fine")}
    error = max(map(abs, endpoints(signed_work["coarse"] - signed_work["fine"])))
    fine_center = sum(endpoints(signed_work["fine"])) / 2
    original_allowed = mp.mpf(str(original["original_response_budget_J"]))
    original_allowance = mp.mpf(str(original["original_response_allowance_J"]))
    report["comparison"] = dict(
        signed_mechanical_J=mechanics,
        signed_mixing_J={r: float(sum(endpoints(w)) / 2) for r, w in signed_work.items()},
        error_J=float(error),
        relative_miss=float(error / abs(fine_center)),
        frozen_passed=bool(error + original_allowance <= original_allowed),
        relative_passed=bool(error + 6 * bound <= abs(fine_center) * bound),
    )
    check(
        report["physical_roots"] == 12
        and report["momentum_stages"] == 0
        and report["work_observers"] == 12
        and report["full_law_ODEs"] == 192,
        "bounded paired eight-phase tracer replay",
    )
    report.update(
        status="verified",
        stage="complete",
        conditional_dense_tracer_verified=True,
        scope="Mechanical work is independently generated for each clock from its own retained provisional turbulence. All corrected fields carry forward, but the provisional forecast is supplied from the archive. A cold-start prospective entry point remains unverified.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "beta", "physical_roots", "momentum_stages", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
