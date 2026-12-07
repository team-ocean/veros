"""Run the original negative western turbulence control at both prospective clocks."""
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
STEM = "eos5-shared-pair-prospective-negative-v1"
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

    from eos5_pair_observation_v1 import saved_float

    minimum_delta = mp.mpf(".01")
    threshold = minimum_delta
    before = load(SPEC["first_horizon"])
    later = load(SPEC["second_horizon"])
    archived = load(SPEC["two_interval_reconciliation"])
    policy = load(SPEC["two_interval_criteria"])
    tangent = load(SPEC["trajectory_tangent"])
    check(
        before["prospective_first_horizon_verified"]
        and archived["two_interval_reconciled_and_verified"]
        and policy["observation_bound_verified"]
        and tangent["verified"],
        "same accepted archive and derivative witnesses",
    )
    original = load(SPEC["original_budget"])["verified"]
    metrics = (
        "mixing_work_J",
        "dissipation_J",
        "friction_credit_J",
        "finite_enthalpy_change_J",
        "nonlinear_pressure_conversion_J",
        "physical_TKE_final_J",
    )

    def amplitude(x):
        return max(map(abs, endpoints(x)))

    def exact_patch_kinetic(opening, closing):
        total = mp.iv.mpf(0)
        for f, u in zip(opening, closing):
            share = sum(t.column is not None for t in f.sides)
            total += face_loss(f.velocity, u, f.thickness, f.area, rho) * share / 2
        return total

    def reservoir(cols, before, after):
        value = mp.iv.mpf(0)
        for c, s, t in zip(cols, before, after):
            w = scalar(rho) * scalar(c.area)
            terms = (
                scalar(a) - scalar(b) + scalar(e) - scalar(f)
                for a, b, e, f in zip(t["energy"], s["energy"], t["EKE"], s["EKE"])
            )
            value += w * sum(scalar(d) * x for d, x in zip(c.width, terms))
        return value

    def enthalpy(c, state):
        T, S = [[scalar(x) + scalar(y) for x, y in zip(a, b)] for a, b in zip(state["high"], state["low"])]
        sub = sum(
            scalar(h) * eos["gsw_dyn_enthalpy"](s, t, scalar(p)) for h, s, t, p in zip(c.thickness, S, T, c.pressure)
        )
        return scalar(rho) * scalar(c.area) * sub

    def whole_budget(columns, faces, order, records, clocks):
        steps = len(records)
        start_state = [dict(high=c.high, low=c.low, energy=c.energy, EKE=c.eddy_energy) for c in columns]
        old_state = start_state
        old_faces = faces
        summed = mp.iv.mpf(0)
        original = mp.iv.mpf(0)
        serialization = mp.iv.mpf(0)
        accumulated_physics = mp.iv.mpf(0)
        accumulated_H = mp.iv.mpf(0)
        kinetic_sum = mp.iv.mpf(0)
        mechanical = []
        for record in records:
            terminal = [arrays(c["endpoint"]) for c in record["columns"]]
            velocity = arrays(record["velocity"])
            after = tuple(velocity[f"{ax}-{x}-{y}"] for ax, x, y in order)
            kinetic = exact_patch_kinetic(old_faces, after)
            rounded = arrays(record["mechanical"])
            issued = scalar(rounded["union"]) - scalar(rounded["exterior"])
            repr_error = issued - kinetic
            check(
                amplitude(repr_error) <= threshold,
                "per-interval native issued work agrees with exact carried velocity under original .01 J limit",
            )
            pressure = sum(saved_float(q["finite_enthalpy_change_J"]) for q in record["columns"])
            conversion_heat = sum(
                saved_float(q["dissipation_J"]) - saved_float(q["nonlinear_pressure_conversion_J"])
                for q in record["columns"]
            )
            balance = reservoir(columns, old_state, terminal) + pressure + conversion_heat - kinetic
            recorded = saved_float(record["energy_defect_J"])
            check(
                amplitude(balance - (recorded + repr_error)) <= threshold,
                "independent interval ledger reconciles the velocity representation difference",
            )
            mechanical.append(float(sum(endpoints(repr_error)) / 2))
            summed += balance
            original += recorded
            serialization += repr_error
            accumulated_physics += conversion_heat
            accumulated_H += pressure
            kinetic_sum += kinetic
            old_state = terminal
            old_faces = [replace(f, velocity=u) for f, u in zip(old_faces, after)]

        check(
            all(float(old_state[1][k]) == v for k, v in zip(("elapsed_source", "elapsed_tracer"), clocks)),
            "unchanged whole trajectory clocks",
        )
        global_kinetic = exact_patch_kinetic(faces, tuple(f.velocity for f in old_faces))
        check(amplitude(global_kinetic - kinetic_sum) <= threshold, "exact kinetic work telescopes independently")
        global_H = sum(enthalpy(col, t) - enthalpy(col, s) for col, s, t in zip(columns, start_state, old_state))
        check(
            amplitude(global_H - accumulated_H) <= threshold,
            "original-to-final enthalpy agrees with independent pressure quadrature",
        )
        whole = reservoir(columns, start_state, old_state) + global_H + accumulated_physics - global_kinetic
        check(amplitude(whole) <= mp.mpf(str(2 * steps * pe)), "unmodified cumulative physical energy allowance")
        check(
            amplitude(whole - summed) <= threshold and amplitude(whole - (original + serialization)) <= threshold,
            "same .01 J whole-path comparison with both ledgers using the actual carried velocities",
        )
        return dict(
            whole_energy_residual_J=list(map(str, endpoints(whole))),
            representation_correction_J=list(map(str, endpoints(serialization))),
            reconciled_agreement_overall_J=str(amplitude(whole - (original + serialization))),
            original_bound_J=2 * steps * pe,
        )

    def observed(entries, side):
        return sum(
            mp.iv.mpf([mp.mpf(v) for v in entry["columns"][side]["independent_density_work_interval_J"]])
            for entry in entries
        )

    def budgets(current):
        last = current[-1]["columns"][1]
        return {
            metric: L(last[metric])
            if metric == "physical_TKE_final_J"
            else sum(L(q["columns"][1][metric]) for q in current)
            for metric in metrics
        }

    def verify_time(horizon, values, energy, frozen=None):
        label = str(horizon)
        difference = amplitude(values["coarse"] - values["fine"])
        reference = abs(sum(endpoints(values["coarse"])) / 2)
        allowance = mp.mpf(policy["combined_work_allowance_J"])
        if horizon == 1:
            fixed = mp.mpf(str(original["original_response_budget_J"]))
            pe_pad = mp.mpf(str(original["original_response_allowance_J"]))
            accepted = difference + pe_pad <= fixed and difference + 6 * minimum_delta <= reference * minimum_delta
        else:
            fixed = frozen
            accepted = difference + allowance <= fixed
        alloc_max = max(abs(v - energy["fine"][label][m]) for m, v in energy["coarse"][label].items())
        check(alloc_max + 3 * horizon * pe <= allocation, "unchanged signed allocation scale")
        report.setdefault("time_comparison", {})[label] = dict(
            measured_east_coarse_J=list(map(str, endpoints(values["coarse"]))),
            measured_east_fine_J=list(map(str, endpoints(values["fine"]))),
            discrepancy_J=str(difference),
            original_limit_J=str(fixed),
            passed=bool(accepted),
        )
        check(accepted, "original signed matched-time mixing gates at horizon " + label)

    beta = -0.001
    key = str(beta)
    all_refs = {
        name: [*before["cases"]["0.0"][name], *later["cases"]["0.0"][name]["new_intervals"]]
        for name in ("coarse", "fine")
    }
    differences = {"1": {}, "2": {}}
    energy = {}
    report["cases"][key] = collections = {}
    for name, ratio in (("coarse", 1), ("fine", 2)):
        report.update(beta=key, using_clocks=name)
        columns, faces, order = initial_state(archive, past_shear, indices, settings, beta)
        cold, flow = columns, faces
        dt = (900.0 / ratio, 43200.0 / ratio)
        collections[name] = record = dict(intervals=[], cumulative_audit={})
        energy[name] = {}
        for n in range(2 * ratio):
            report["interval"] = n + 1
            cold, flow, current = fresh_pair(cold, flow, dt, times(dt, n), f"negative-{name}-{n+1}")
            record["intervals"].append(current)
            if (n + 1) % ratio:
                continue
            horizon = (n + 1) // ratio
            label = str(horizon)
            record["cumulative_audit"][label] = whole_budget(
                columns, faces, order, record["intervals"], (900 * horizon, 43200 * horizon)
            )
            differences[label][name] = observed(record["intervals"], 1) - observed(all_refs[name][: n + 1], 1)
            energy[name][label] = budgets(record["intervals"])
            if name == "coarse" and horizon == 2:
                frozen = abs(sum(endpoints(differences[label][name])) / 2) * minimum_delta
                check(
                    frozen > mp.mpf(policy["combined_work_allowance_J"]),
                    "freeze resolved negative coarse budget ahead of fine calculations",
                )
                report["frozen_new_coarse_budget_J"] = str(frozen)
            if name == "fine":
                verify_time(horizon, differences[label], energy, frozen)
            save()

    report["stage"] = "centered coarse trajectory comparison"
    opening = load(SPEC["first_corrected_tangent"])
    ending = load(SPEC["second_corrected_tangent"])
    positive = [before["cases"]["0.001"]["coarse"][0], later["cases"]["0.001"]["coarse"]["new_intervals"][0]]
    negative = collections["coarse"]["intervals"]
    baselines = all_refs["coarse"]
    radius = mp.mpf(".001")
    work_effects = [[], []]
    for i, directions in enumerate((opening["first_interval_carry"]["columns"], ending["columns"])):
        for s, direction in enumerate(directions):
            side = direction["side"]
            optimum = arrays(direction["outputs"])
            low, high = (arrays(z[i]["columns"][s]["accepted"]) for z in (negative, positive))
            for field in ("end", "mean", "mean_mu", "mean_kh", "heat", "work", "N", "cn_delta"):
                central = (high[field].astype(L) - low[field].astype(L)) / (2 * L(".001"))
                prediction = optimum[field].astype(L)
                limit = L("1e-8") + L(".002") * np.max(abs(prediction))
                check(
                    np.max(abs(central - prediction)) <= limit,
                    f"original centered finite derivative {i+1}/{side}/{field}",
                )
            response = observed([negative[i]], s) - observed([baselines[i]], s)
            slope = mp.mpf(str(direction["slope_J"]))
            check(
                amplitude(response + radius * slope) <= abs(sum(endpoints(response)) / 2) * mp.mpf(".1"),
                "original useful negative work prediction " + side,
            )
            work_effects[s].append(response)
    for s, data in enumerate(tangent["work_sensitivity"]):
        expected = mp.mpf(data["slope_J"][2])
        centered = (observed(positive, s) - observed(negative, s)) / (2 * radius)
        check(
            amplitude(centered - expected) <= mp.mpf("1e-8") + mp.mpf(".002") * abs(expected),
            "original centered cumulative mixing sensitivity " + data["side"],
        )
        signed = sum(work_effects[s])
        check(
            amplitude(signed + radius * expected) <= abs(sum(endpoints(signed)) / 2) * mp.mpf(".1"),
            "original useful cumulative negative work prediction " + data["side"],
        )
    check(
        report["momentum_stages"] == 72
        and report["physical_roots"] == 60
        and report["work_observers"] == 12
        and report["full_law_ODEs"] == 360,
        "bounded sole negative trajectory on the two original clocks",
    )
    report.update(
        status="verified",
        stage="complete",
        negative_trajectory_verified=True,
        scope="Original large negative control, matched-time energy and mixing at both horizons, full coarse centered derivatives at the original large radius. Small original radii and Taylor tests remain open.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "beta", "physical_roots", "momentum_stages", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
