"""Resolve work timing within each half while keeping full momentum work fixed."""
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
STEM = "eos5-shared-pair-quarter-shape-v3"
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

    old = load(SPEC["two_phase_comparison"])
    check(
        old["status"] == "failed" and old["stage"] == "first interval signed mixing" and old["root_observers"] == 8,
        "both original two-phase trajectories physically admitted",
    )
    predictor = load(SPEC["quarter_prediction"])
    reference = load(SPEC["fine_reference"])
    original = load(SPEC["original_one_interval"])
    check(
        predictor["causal_quarter_work_verified"]
        and reference["stage"] == "matched-time comparisons"
        and reference["refined_east_witnesses"] == 8,
        "admitted full work and fine reference",
    )
    eos = thermodynamics(text)
    frozen = original["verified"]
    pe_allowance = L(frozen["original_response_allowance_J"])
    original_budget = L(frozen["original_response_budget_J"])
    limit = mp.mpf(".01")
    report["root_observers"] = 0
    clocks = (900.0, 43200.0)
    rho = settings["rho_0"]
    for beta in (0.0, 0.001):
        key = str(beta)
        report.update(stage="scheduled tracer", beta=beta)
        columns, faces, order = initial_state(archive, past_shear, indices, settings, beta)
        report["cases"][key] = case = dict()
        forecast = predictor["cases"][key]
        full = forecast["full"]
        diag = arrays(full["diagnostics"])
        full_vel = arrays(full["velocities"])
        predicted_rates = arrays(full["work"])
        work = dict(
            shear=tuple(diag[s + "_shear"] for s in ("west", "east")),
            assigned=diag["assigned"],
            bounds=diag["bounds"],
            union=L(full["union_J"]),
            exterior=L(full["exterior_J"]),
        )
        first_three = [
            [arrays(r["solver_inputs"])["friction_rate"].astype(L) for r in item["columns"]]
            for item in forecast["quarters"]
        ]
        mid = [arrays(c["accepted"]) for c in forecast["quarters"][1]["columns"]]
        hints = [(u["input_mu"], u["input_kh"]) for u in mid]
        timing = "four_quarters"
        report["timing"] = timing
        case[timing] = entry = dict(columns=[])
        combined = L(0)
        for i, (side, c) in enumerate(zip(("west", "east"), columns)):
            label = f"{key}-{timing}-{side}"
            present = [rates[i] for rates in first_three]
            total = predicted_rates[side].astype(L)
            remaining = 4 * total - sum(present)
            check(np.all(remaining >= 0), "nonnegative fourth-phase credit at fixed total")
            schedule = np.stack((*present, remaining))
            solved = _solve_column(c, clocks, settings, schedule, work, i, hints[i])
            report["physical_roots"] += 1
            inputs = snapshot("solver-inputs", solved["inputs"])
            physical, end = independent_audit(solved, c, settings, phase_audit, G, F, pe, (0.0, 0.0))
            physical["solver_inputs"] = inputs
            weight = L(rho) * L(c.area) * c.width.astype(L)
            combined += np.dot(
                weight,
                end["energy"].astype(L) - c.energy.astype(L) + end["EKE"].astype(L) - c.eddy_energy.astype(L),
            )
            combined += (
                L(physical["dissipation_J"])
                - L(physical["nonlinear_pressure_conversion_J"])
                + L(physical["finite_enthalpy_change_J"])
            )
            assigned = sum(
                face_loss(f.velocity, full_vel[f"{ax}-{x}-{y}"], f.thickness, f.area, rho) / 2
                for f, (ax, x, y) in zip(faces, order)
                if any(s.column == i for s in f.sides)
            )
            geom = dict(
                rho=rho,
                gravity=settings["grav"],
                area=c.area,
                dt_mom=clocks[0],
                dt_tracer=clocks[1],
                h=c.thickness,
                d=c.spacing,
                pressure=c.pressure,
                width=c.width,
            )
            initial = dict(high=c.high, low=c.low, energy=c.energy, EKE=c.eddy_energy)
            witnesses, enthalpy = mixing_witnesses(eos, geom, initial, end, solved["output"], physical, assigned)
            check(
                hull_error(assigned, physical["friction_credit_J"]) <= limit
                and hull_error(enthalpy, physical["finite_enthalpy_change_J"]) <= limit
                and all(hull_error(v, physical["mixing_work_J"]) <= limit for v in witnesses.values()),
                "independent physical work pressure and budget at original work precision",
            )
            report["root_observers"] += 1
            physical["independent_density_work_interval_J"] = list(map(str, endpoints(witnesses["density"])))
            entry["columns"].append(physical)
            save()
        defect = combined - work["union"] + work["exterior"]
        check(abs(defect) <= 2 * L(pe), "original paired energy with exterior share")
        entry["pair_energy_defect_J"] = float(defect)
        save()
        check(
            all(
                abs(L(a["friction_credit_J"]) - L(b["friction_credit_J"])) <= L(".01")
                for a, b in zip(case[timing]["columns"], old["cases"][key]["quarter_timed"]["columns"])
            ),
            "four phases use the same original resolved total as the two-phase timing",
        )
    expected = reference["horizons"]["1"]["fine_effect_interval_J"]
    expected = mp.iv.mpf([mp.mpf(x) for x in expected])
    density_truth = sum(endpoints(expected)) / 2
    same_time = {}
    for timing in ("four_quarters",):
        perturb = report["cases"]["0.001"][timing]["columns"][1]
        base = report["cases"]["0.0"][timing]["columns"][1]

        def density(entry):
            return mp.iv.mpf([mp.mpf(x) for x in entry["independent_density_work_interval_J"]])

        observed = density(perturb) - density(base)
        lower, upper = endpoints(observed - expected)
        miss = max(abs(lower), abs(upper))
        same_time[timing] = dict(
            response_J=float(sum(endpoints(observed)) / 2),
            fine_response_J=float(density_truth),
            error_J=float(miss),
            error_fraction=float(miss / abs(density_truth)),
            frozen_budget_passed=bool(miss + mp.mpf(str(pe_allowance)) <= mp.mpf(str(original_budget))),
            finer_one_percent_passed=bool(miss + 6 * limit <= abs(density_truth) * mp.mpf(".01")),
        )
    report["same_time"] = same_time
    report["stage"] = "first interval signed mixing"
    check(
        report["physical_roots"] == 4
        and report["momentum_stages"] == 0
        and report["full_law_ODEs"] == 32
        and report["root_observers"] == 4,
        "bounded original physical roots and paired observer budgets",
    )
    check(
        all(same_time["four_quarters"][key] for key in ("frozen_budget_passed", "finer_one_percent_passed")),
        "quarter-resolved mixing passes original and independent first-interval comparison",
    )
    report.update(
        status="verified",
        stage="complete",
        quarter_resolved_first_interval_verified=True,
        scope="Single coarse correction from initial data at zero and +0.001. Each early quarter uses forecast work with the fourth receiving the unchanged total remainder. The two-interval correction and strict refinement of the same quarter-step scheme remain separate.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "beta", "physical_roots", "momentum_stages", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
