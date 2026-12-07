"""Compare the prospective measured-work method through two complete original intervals."""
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
STEM = "eos5-shared-pair-prospective-second-v2"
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

    from eos5_dense_forecast_viscosity_v1 import phase_means
    from benchmarks.ad_demos.prepared_pair import _face_work, _viscosity

    diagnostic = load(SPEC["diagnostic"])
    original = load(SPEC["original_budget"])["verified"]
    allocation = load(SPEC["allocation_specification"])["allocation_budget_J"]
    check(
        diagnostic["conditional_dense_tracer_verified"] and diagnostic["comparison"]["frozen_passed"],
        "independently certified conditional prerequisite",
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

    def carry_shear(cols, opening, closing):
        values = [np.zeros(len(c.energy), dtype=L) for c in cols]
        for f, u in zip(opening, closing):
            mid = np.diff((f.velocity.astype(L) + u.astype(L)) / 2) / f.spacing.astype(L)
            for side in f.sides:
                if side.column is not None:
                    j = side.column
                    share = L(f.area) / (2 * L(cols[j].area))
                    values[j][side.offset : side.offset + len(mid)] += share * mid**2
        return tuple(x.astype(float) for x in values)

    def times(d, factor):
        return tuple(t * factor for t in d)

    def velocities(items, value):
        return [replace(f, velocity=u) for f, u in zip(items, value)]

    def face_snapshot(items):
        return snapshot("face-velocities", {f"{axis}-{x}-{y}": f.velocity for (axis, x, y), f in zip(order, items)})

    def fresh_pair(columns, faces, clocks, offset, tag):
        global label
        lead = []
        rates = []
        candidates = columns
        moving = faces
        subclock = times(clocks, 0.25)
        mu = [tuple(_viscosity(c.energy, c.stratification, c.thickness, settings) for c in columns)]
        for quarter in range(3):
            report.update(stage="prospective quarter", quarter=quarter + 1)
            save()
            moment = _face_work(candidates, moving, mu[-1], subclock[0], rho)
            report["momentum_stages"] += 1
            hints = []
            for c, applied in zip(candidates, mu[-1]):
                raw = settings["c_k"] * c.energy * np.sqrt(2 / c.stratification)
                pr = np.clip(6.6 * c.stratification / np.maximum(c.preceding_shear, 1e-12), 1, 10)
                kh = np.maximum(c.background, raw / pr)
                kh[-1] = 0
                hints.append((applied, kh))
            t0 = tuple(a + b for a, b in zip(offset, times(subclock, quarter)))
            out, candidates, defect = advance(
                candidates,
                moving,
                subclock,
                t0,
                moment,
                tuple(r[None, :] for r in moment["rates"]),
                hints,
                half_audit,
                tag + f"-lead{quarter+1}",
            )
            moving = velocities(moving, moment["velocity"])
            mu.append(tuple(_viscosity(c.energy, c.stratification, c.thickness, settings) for c in candidates))
            lead.append(dict(columns=out, budget_error_J=defect))
            rates.append(tuple(arrays(r["solver_inputs"])["friction_rate"].astype(L) for r in out))
        report["stage"] = "new four-phase forecast"
        save()
        average = tuple(np.mean(np.stack(m), axis=0) for m in zip(*mu))
        mechanical = _face_work(columns, faces, average, clocks[0], rho)
        report["momentum_stages"] += 1
        forcing = []
        for history, total in zip(zip(*rates), mechanical["rates"]):
            left = 4 * total - sum(history)
            check(np.all(left >= 0), "original positive final provisional work phase")
            forcing.append(np.stack((*history, left)))
        mid = [arrays(x["accepted"]) for x in lead[1]["columns"]]
        hints = [(r["input_mu"], r["input_kh"]) for r in mid]
        forecast, _, provisional_defect = advance(
            columns, faces, clocks, offset, mechanical, forcing, hints, phase_audit, tag + "-forecast"
        )
        label = tag + "-forecast"
        jax.clear_caches()
        report["stage"] = "native work from the prospective viscosity history"
        save()
        phase_viscosities = []
        for record in forecast:
            phase_viscosities.append(
                tuple(
                    phase_means(
                        arrays(record["solver_inputs"]),
                        arrays(record["accepted"]),
                        arrays(record["accepted_event"]),
                        settings,
                        2,
                    )
                )
            )
        moments = []
        moving = faces
        for viscosity in zip(*phase_viscosities):
            stage = _face_work(columns, moving, viscosity, clocks[0] / 8, rho)
            report["momentum_stages"] += 1
            moments.append(stage)
            moving = velocities(moving, stage["velocity"])
        outgoing = tuple(f.velocity for f in moving)
        measured = {key: sum(m[key] for m in moments) for key in ("assigned", "bounds", "union", "exterior")}
        measured.update(velocity=outgoing, shear=carry_shear(columns, faces, outgoing))
        cumulative = sum(face_loss(f.velocity, u, f.thickness, f.area, rho) for f, u in zip(faces, outgoing))
        check(
            hull_error(cumulative, measured["union"]) <= bound,
            "native work independently telescopes across all eight windows",
        )
        schedule = tuple(np.stack(g) for g in zip(*(m["rates"] for m in moments)))
        check(
            all(x.shape[0] == 8 and np.all(x >= 0) for x in schedule), "physical support in all newly resolved phases"
        )
        record = [arrays(r["accepted"]) for r in forecast]
        hints = [(r["input_mu"], r["input_kh"]) for r in record]
        report["stage"] = "final corrected tracer and energy"
        save()
        final, carried, defect = advance(
            columns, faces, clocks, offset, measured, schedule, hints, phase_audit, tag + "-corrected"
        )
        label = tag + "-corrected"
        endpoint = face_snapshot(moving)
        raw = {key: np.asarray(measured[key]) for key in ("assigned", "bounds", "union", "exterior")}
        raw.update(west=schedule[0], east=schedule[1])
        work = snapshot("mechanical-work", raw)
        jax.clear_caches()
        return (
            carried,
            moving,
            dict(
                columns=final,
                velocity=endpoint,
                mechanical=work,
                energy_defect_J=defect,
                forecast=forecast,
                forecast_energy_defect_J=provisional_defect,
                leads=lead,
            ),
        )

    before = load(SPEC["first_horizon"])
    policy = load(SPEC["two_interval_criteria"])
    check(
        before["prospective_first_horizon_verified"]
        and before["comparison"]["frozen_passed"]
        and before["comparison"]["relative_passed"],
        "both unchanged first-horizon response limits",
    )
    check(
        policy["observation_bound_verified"] and policy["combined_work_allowance_J"] == "0.12",
        "same certified two-interval response allowance",
    )
    metrics = (
        "mixing_work_J",
        "dissipation_J",
        "friction_credit_J",
        "finite_enthalpy_change_J",
        "nonlinear_pressure_conversion_J",
        "physical_TKE_final_J",
    )

    def recover(columns, faces, previous, expected):
        carried = []
        for c, entry in zip(columns, previous["columns"]):
            endpoint = arrays(entry["endpoint"])
            root = arrays(entry["accepted"])
            check(
                tuple(float(endpoint[key]) for key in ("elapsed_source", "elapsed_tracer")) == expected
                and np.array_equal(endpoint["energy"], root["end"]),
                "recover exact accepted predecessor thermodynamics and clocks",
            )
            carried.append(
                replace(
                    c,
                    high=endpoint["high"],
                    low=endpoint["low"],
                    energy=endpoint["energy"],
                    eddy_energy=endpoint["EKE"],
                    preceding_shear=endpoint["preceding_shear"],
                    stratification=root["Nnew"],
                )
            )
        u = arrays(previous["velocity"])
        return carried, velocities(faces, tuple(u[f"{label}-{x}-{y}"] for label, x, y in order))

    def whole_budget(columns, faces, final_faces, history):
        whole = L(0)
        for i, c in enumerate(columns):
            traced = [step["columns"][i] for step in history]
            ending = arrays(traced[-1]["endpoint"])
            weight = L(rho) * L(c.area) * c.width.astype(L)
            whole += np.dot(
                weight,
                ending["energy"].astype(L) - c.energy.astype(L) + ending["EKE"].astype(L) - c.eddy_energy.astype(L),
            )
            for q in traced:
                whole += (
                    L(q["dissipation_J"]) - L(q["nonlinear_pressure_conversion_J"]) + L(q["finite_enthalpy_change_J"])
                )
        union = mp.iv.mpf(0)
        outside = mp.iv.mpf(0)
        for old, new in zip(faces, final_faces):
            loss = face_loss(old.velocity, new.velocity, old.thickness, old.area, rho)
            union += loss
            outside += loss * sum(s.column is None for s in old.sides) / 2
        residual = whole - L(str(sum(endpoints(union - outside)) / 2))
        independently_summed = sum(L(w["energy_defect_J"]) for w in history)
        budget = 2 * len(history) * L(pe)
        check(
            abs(residual) <= budget and abs(residual - independently_summed) <= L(".01"),
            "whole two-interval original kinetic and pressure energy audit",
        )
        return dict(
            residual_J=float(residual), bound_J=float(budget), interval_sum_residual_J=float(independently_summed)
        )

    signals = {}
    tallies = {}
    frozen = None
    offsets = (900.0, 43200.0)
    for name, steps in (("coarse", 1), ("fine", 2)):
        results = {}
        tallies[name] = {}
        dt = (900.0 / steps, 43200.0 / steps)
        for beta in (0.0, 0.001):
            key = str(beta)
            report.update(beta=key, using_clocks=name)
            initial_cols, initial_faces, order = initial_state(archive, past_shear, indices, settings, beta)
            prior = before["cases"][key][name]
            check(len(prior) == steps, "original first-window history has exact interval count")
            cold, flow = recover(initial_cols, initial_faces, prior[-1], offsets)
            case = report["cases"].setdefault(key, {})
            case[name] = result = dict(new_intervals=[])
            for n in range(steps):
                report["interval"] = steps + n + 1
                elapsed_offset = tuple(a + b for a, b in zip(offsets, times(dt, n)))
                cold, flow, current = fresh_pair(cold, flow, dt, elapsed_offset, f"{key}-{name}{steps+n+1}")
                result["new_intervals"].append(current)
                save()
            history = [*prior, *result["new_intervals"]]
            ending = arrays(history[-1]["columns"][1]["endpoint"])
            check(
                float(ending["elapsed_source"]) == 1800.0 and float(ending["elapsed_tracer"]) == 86400.0,
                "matched complete two-interval physical clocks",
            )
            result["whole_patch"] = whole_budget(initial_cols, initial_faces, flow, history)
            result["entire_east_history"] = [r["columns"][1]["endpoint"] for r in history]
            east = [w["columns"][1] for w in history]
            total = sum(mp.iv.mpf([mp.mpf(v) for v in r["independent_density_work_interval_J"]]) for r in east)
            results[key] = total
            tallies[name][key] = {
                m: (L(east[-1][m]) if m == "physical_TKE_final_J" else sum(L(q[m]) for q in east)) for m in metrics
            }
            save()
        signals[name] = results["0.001"] - results["0.0"]
        if name == "coarse":
            # Freeze at one percent of the measured coarse response before any
            # second-window fine forecast can run.
            frozen = abs(sum(endpoints(signals[name])) / 2) * mp.mpf(".01")
            check(frozen > mp.mpf(policy["combined_work_allowance_J"]), "resolved frozen two-interval budget")
            report["frozen_new_coarse_budget_J"] = str(frozen)
            save()

    report["stage"] = "prospective two-interval matched-time comparison"
    check(frozen is not None, "freeze the budget before any fine result")
    for key, case in report["cases"].items():
        case["allocation_differences_J"] = {
            m: float(tallies["fine"][key][m] - tallies["coarse"][key][m]) for m in metrics
        }
        check(
            all(abs(v) + 6 * pe <= allocation for v in case["allocation_differences_J"].values()),
            "original paired allocation scale with two-interval pressure allowances",
        )
    mismatch = max(map(abs, endpoints(signals["coarse"] - signals["fine"])))
    centers = {name: sum(endpoints(value)) / 2 for name, value in signals.items()}
    allowance = mp.mpf(policy["combined_work_allowance_J"])
    passed = mismatch + allowance <= frozen
    report["comparison"] = dict(
        signed_mixing_J={name: float(x) for name, x in centers.items()},
        two_interval_error_J=float(mismatch),
        two_interval_relative_miss=float(mismatch / abs(centers["coarse"])),
        frozen_one_percent_budget_J=float(frozen),
        original_independent_work_allowance_J=float(allowance),
        unchanged_first_window_passed=True,
        two_window_passed=bool(passed),
    )
    check(
        report["momentum_stages"] == 72
        and report["physical_roots"] == 60
        and report["work_observers"] == 12
        and report["full_law_ODEs"] == 360,
        "bounded second-window work and original independently verified physics",
    )
    check(passed, "original two-interval one-percent signed response requirement")
    report.update(
        status="verified",
        stage="complete",
        prospective_two_horizon_verified=True,
        scope="Positive western direction in the original prescribed pair over both physical clocks. Forecasts are regenerated from each corrected state. The reusable trajectory derivative and opposite sign remain separate.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "beta", "physical_roots", "momentum_stages", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
