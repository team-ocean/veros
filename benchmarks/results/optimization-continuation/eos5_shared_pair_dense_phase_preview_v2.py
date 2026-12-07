"""Check the chronological momentum work from smaller integrations of the same turbulence forecasts."""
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
STEM = "eos5-shared-pair-dense-phase-preview-v2"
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

    recovered = load(SPEC["same_work"])
    coarse = load(SPEC["coarse_forecast"])
    fine = load(SPEC["fine_forecast"])
    previous = load(SPEC["four_phase_work"])
    check(
        recovered["identical_mechanical_timing_verified"] and recovered["comparison"]["original_frozen_passed"],
        "known causal need for temporally resolved work",
    )
    eos = thermodynamics(text)
    rho = settings["rho_0"]
    report["phase_paths"] = 0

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

    def reported_old(case, orientation, columns):
        width = L(rho) * L(columns[1].area) * columns[1].width.astype(L)
        rates = []
        for row in case[orientation]:
            open = arrays(row["columns"][1]["solver_inputs"])
            raw = open["source_schedule"].astype(L) - open["eke_rate"].astype(L)
            for rr in raw:
                power = np.dot(rr, width)
                if orientation == "coarse":
                    rates.extend([power, power])
                else:
                    rates.append(power)
        return np.asarray(rates, dtype=L) * L("112.5")

    measured = {}
    for beta in (0.0, 0.001):
        key = str(beta)
        columns, faces, order = initial_state(archive, past_shear, indices, settings, beta)
        report["cases"][key] = case = {}
        inputs = dict(
            coarse=[coarse["cases"][key]["four_quarters"]["columns"]],
            fine=[window["columns"] for window in fine["cases"][key]["intervals"]],
        )
        measured[key] = {}
        for resolution, forecasts in inputs.items():
            current = faces
            buckets = []
            case[resolution] = observations = []
            prior_east = reported_old(previous["cases"][key], resolution, columns)
            for step, roots in enumerate(forecasts):
                report.update(stage="resolved forecast work", beta=key, resolution=resolution, step=step)
                save()
                paths = []
                for item in roots:
                    host = arrays(item["solver_inputs"])
                    out = arrays(item["accepted"])
                    trace = arrays(item["accepted_event"])
                    paths.append(list(phase_means(host, out, trace, settings, 2)))
                    report["phase_paths"] += 1
                subdivisions = tuple(zip(*paths))
                opening_faces = current
                dt = (900.0 / len(forecasts)) / len(subdivisions)
                ledgers = []
                for viscosities in subdivisions:
                    mech = _face_work(columns, current, viscosities, dt, rho)
                    report["momentum_stages"] += 1
                    current = [replace(f, velocity=u) for f, u in zip(current, mech["velocity"])]
                    ledgers.append(mech)
                    buckets.append(L(mech["assigned"][1]))
                vel = tuple(f.velocity for f in current)
                label = f"{key}-{resolution}{step+1}"
                rates = tuple(np.stack(group) for group in zip(*(item["rates"] for item in ledgers)))
                sums = {name: sum(x[name] for x in ledgers) for name in ("assigned", "bounds", "union", "exterior")}
                raw = dict(
                    west=rates[0],
                    east=rates[1],
                    assigned=sums["assigned"],
                    bounds=sums["bounds"],
                    union=np.asarray(sums["union"]),
                    exterior=np.asarray(sums["exterior"]),
                    dt_mom=np.asarray(8 * dt),
                    dt_tracer=np.asarray(8 * dt * 48),
                )
                for side, v in zip(("west", "east"), carry_shear(columns, opening_faces, vel)):
                    raw[side + "_shear"] = v
                telescoped = sum(face_loss(f.velocity, u, f.thickness, f.area, rho) for f, u in zip(opening_faces, vel))
                check(
                    hull_error(telescoped, sums["union"]) <= mp.mpf(".01"),
                    "independently reconstructed work across all smaller momentum intervals",
                )
                check(
                    all(np.all(group >= 0) for group in rates),
                    "all chronological phases contain supported mechanical work",
                )
                observations.append(
                    dict(
                        work=snapshot("physical-work", raw),
                        velocity=snapshot(
                            "face-velocity", {f"{a}-{i}-{j}": f.velocity for (a, i, j), f in zip(order, current)}
                        ),
                    )
                )
                save()
            fused = np.asarray(buckets, dtype=L)
            if resolution == "fine":
                fused = fused.reshape(8, 2).sum(axis=1)
            check(len(fused) == 8 and len(prior_east) == 8, "original matched physical phase horizon")
            measured[key][resolution] = (fused, prior_east)
    score = {}
    for choice, k in (("dense", 0), ("four_phase", 1)):
        signal = {r: measured["0.001"][r][k] - measured["0.0"][r][k] for r in ("coarse", "fine")}
        delta = signal["coarse"] - signal["fine"]
        coarse, fine = map(sum, (signal["coarse"], signal["fine"]))
        score[choice] = dict(
            coarse_effect_J=float(coarse),
            fine_effect_J=float(fine),
            total_miss_J=float(abs(coarse - fine)),
            total_relative_miss=float(abs(coarse - fine) / abs(fine)),
            maximum_cumulative_arrival_miss_J=float(np.max(abs(np.cumsum(delta)))),
            phase_arrival_differences_J=list(map(float, delta)),
        )
    report["comparison"] = score
    report["dense_arrival_improved"] = (
        score["dense"]["maximum_cumulative_arrival_miss_J"] < score["four_phase"]["maximum_cumulative_arrival_miss_J"]
    )
    check(
        report["momentum_stages"] == 48 and report["physical_roots"] == 0 and report["phase_paths"] == 12,
        "bounded momentum-only arrival analysis",
    )
    report.update(
        status="verified",
        stage="complete",
        dense_forecast_work_verified=True,
        scope="Smaller each-phase averages of the retained provisional turbulence. All phase energy comes from newly resolved momentum. A corrected tracer result and a prospective reusable forecast are not tested here.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "beta", "physical_roots", "momentum_stages", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
