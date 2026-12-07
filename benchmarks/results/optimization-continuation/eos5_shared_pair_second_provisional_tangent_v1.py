"""Verify the complete inherited four-phase forecast direction of the second corrected interval."""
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
STEM = "eos5-shared-pair-second-provisional-tangent-v1"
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

    from benchmarks.ad_demos.prepared_column_events import integrate_preceding_shear as preceding_event
    from benchmarks.ad_demos.prepared_column_native import _increments, _stability
    from benchmarks.ad_demos.prepared_pair import _viscosity
    import jax
    import jax.numpy as jnp

    def host_tree(values):
        return {k: np.asarray(v).copy() for k, v in values.items()}

    from eos5_column_reference_v2 import exact
    from eos5_shared_face_linear_momentum_v1 import allocate_face_power
    from eos5_carried_tracer_variation_v1 import prepare_reference
    from eos5_carried_event_variation_v1 import event_reference

    physical_pair = load(SPEC["first_horizon"])
    energy_proof = load(SPEC["second_energy_audit"])
    entry = load(SPEC["first_corrected_tangent"])
    check(
        physical_pair["prospective_first_horizon_verified"]
        and energy_proof["two_interval_reconciled_and_verified"]
        and entry["independent_paired_finite_check"]["verified"],
        "unchanged accepted second horizon and first derivative",
    )
    predecessors = [load(x) for x in SPEC["leads"]]
    check(
        all(
            x["prospective_carried_lead_verified"] and x["interval"] == 2 and x["lead"] == i
            for i, x in enumerate(predecessors, 1)
        ),
        "all three admitted second forecast quarters",
    )
    second = load(SPEC["second_horizon"])
    retained = [second["cases"][k]["coarse"]["new_intervals"][0] for k in ("0.0", "0.001")]
    baselines, signed = (x["forecast"] for x in retained)
    origin, frozen_faces, order = initial_state(archive, past_shear, indices, settings, 0.0)
    incoming = physical_pair["cases"]["0.0"]["coarse"][0]["columns"]
    first_carry = entry["first_interval_carry"]
    mechanical = arrays(first_carry["mechanical"])
    faces = [replace(f, velocity=mechanical[f"{a}-{x}-{y}_velocity"]) for f, (a, x, y) in zip(frozen_faces, order)]
    prior_velocity = tuple(mechanical[f"{a}-{x}-{y}_velocity_tangent"] for a, x, y in order)
    initial = []
    hosts = [arrays(q["solver_inputs"]) for q in baselines]
    inherited = [arrays(item["carry"]) for item in first_carry["columns"]]
    for col, state, host in zip(origin, incoming, hosts):
        root, endpoint = arrays(state["accepted"]), arrays(state["endpoint"])
        check(
            all(np.array_equal(host[k], endpoint[k]) for k in ("high", "low", "energy", "preceding_shear")),
            "exact first end feeds the second provisional opening",
        )
        initial.append(
            replace(
                col,
                high=endpoint["high"],
                low=endpoint["low"],
                energy=endpoint["energy"],
                eddy_energy=endpoint["EKE"],
                preceding_shear=endpoint["preceding_shear"],
                stratification=root["Nnew"],
            )
        )
    linked = [[arrays(e["carry"]) for e in row["columns"]] for row in predecessors]
    lead_rates = [arrays(row["mechanical_carry"]) for row in predecessors]
    open_mu = tuple(_viscosity(c.energy, c.stratification, c.thickness, settings) for c in initial)
    check(
        all(same(v, c["viscosity"]) for v, c in zip(open_mu, inherited)),
        "live inherited viscosity at the exact provisional opening",
    )
    coeff = tuple((base + sum(q[i]["viscosity"] for q in linked)) / 4 for i, base in enumerate(open_mu))
    dmu = tuple(
        (c["viscosity_tangent"] + sum(q[i]["viscosity_tangent"] for q in linked)) / 4 for i, c in enumerate(inherited)
    )
    check(
        all(float(h["dt_mom"]) == 900 and float(h["dt_tracer"]) == 43200 for h in hosts),
        "original full provisional clocks",
    )
    rho = settings["rho_0"]
    dt, tr = L(900), L(43200)
    sizes = tuple(len(c.energy) for c in initial)
    report.update(
        native_JVP_products=0,
        independent_face_systems=0,
        columns=[],
        independent_CN_tangent_solves=0,
        independent_phase_variations=0,
    )
    face_params = []
    for f in faces:
        n = len(f.spacing)
        sides = [
            dict(
                column=s.column,
                offset=s.offset,
                viscosity=s.exterior_viscosity if s.column is None else coeff[s.column][s.offset : s.offset + n],
            )
            for s in f.sides
        ]
        owners = [
            dict(column=s.column, offset=s.offset, weight=f.area / (2 * initial[s.column].area))
            for s in f.sides
            if s.column is not None
        ]
        face_params.append(dict(u=f.velocity, h=f.thickness, d=f.spacing, area=f.area, sides=sides, owners=owners))

    def earlier(beta):
        applied = tuple(jnp.asarray(v) + beta * jnp.asarray(d) for v, d in zip(coeff, dmu))
        moving = [dict(f, u=jnp.asarray(f["u"]) + beta * jnp.asarray(du)) for f, du in zip(face_params, prior_velocity)]
        rates, increments = allocate_face_power(applied, moving, float(dt), sizes)
        shear = [jnp.zeros(n, dtype=jnp.float64) for n in sizes]
        for f, de in zip(moving, increments):
            s = (jnp.diff(f["u"]) + jnp.diff(de) / 2) / f["d"]
            for o in f["owners"]:
                i, k = o["column"], o["offset"]
                shear[i] = shear[i].at[k : k + len(s)].add(o["weight"] * s**2)
        return rates, tuple(f["u"] + d for f, d in zip(moving, increments)), tuple(shear)

    z = jnp.float64(0)
    primal, direction = jax.jit(lambda x: jax.jvp(earlier, (x,), (jnp.ones_like(x),)))(z)
    implemented = (
        tuple(map(np.asarray, primal[0])),
        tuple(map(np.asarray, primal[1])),
        tuple(map(np.asarray, primal[2])),
    )
    velocity_tangent = tuple(map(np.asarray, direction[1]))
    rate_tangent = tuple(map(np.asarray, direction[0]))
    shear_tangent = tuple(map(np.asarray, direction[2]))
    independent_rates = [mp.matrix(n, 1) for n in sizes]
    independent_shear = [mp.matrix(n, 1) for n in sizes]

    for face, observed, du in zip(face_params, velocity_tangent, prior_velocity):
        av = []
        dv = []
        for k in range(len(face["d"])):
            av.append(sum(exact(s["viscosity"][k]) for s in face["sides"]) / 2)
            dv.append(
                sum(exact(dmu[s["column"]][s["offset"] + k]) / 2 for s in face["sides"] if s["column"] is not None)
            )
        d_open = mp.matrix(list(map(exact, du)))
        old = mp.matrix(list(map(exact, face["u"])))
        pair = (mp.eye(len(old)), mp.matrix(len(old), len(old)))
        for k in range(len(old) - 1):
            for matrix, terms in zip(pair, (av, dv)):
                f = exact(dt) * terms[k] / exact(face["d"][k])
                left = f / exact(face["h"][k])
                right = f / exact(face["h"][k + 1])
                matrix[k, k] += left
                matrix[k, k + 1] -= left
                matrix[k + 1, k] -= right
                matrix[k + 1, k + 1] += right
        carrying = mp.lu_solve(pair[0], old)
        dot = mp.lu_solve(pair[0], d_open - pair[1] * carrying)
        check(
            all(abs(exact(a) - b) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(b) for a, b in zip(observed, dot)),
            "independent carried staggered momentum sensitivity",
        )
        report["independent_face_systems"] += 1
        for k in range(len(old) - 1):
            d = exact(face["d"][k])
            s0 = (old[k + 1] - old[k]) / d
            s1 = (carrying[k + 1] - carrying[k]) / d
            mid = (s0 + s1) / 2
            ds0 = (d_open[k + 1] - d_open[k]) / d
            ds1 = (dot[k + 1] - dot[k]) / d
            dmid = (ds0 + ds1) / 2
            work = dv[k] * s1 * mid + av[k] * (ds1 * mid + s1 * dmid)
            for o in face["owners"]:
                i, j = o["column"], o["offset"] + k
                independent_rates[i][j] += exact(o["weight"]) * work
                independent_shear[i][j] += 2 * exact(o["weight"]) * mid * dmid
    for i, side in enumerate(("west", "east")):
        label = "forecast-" + side
        report["side"] = side
        physical = baselines[i]
        host = hosts[i]
        known = arrays(physical["accepted"])
        stored_event = arrays(physical["accepted_event"])
        host.update(mu=known["input_mu"], kh=known["input_kh"])
        check(
            same(implemented[0][i], host["friction_rate"]), "native remapped work reproduces actual provisional input"
        )
        W = L(rho) * L(initial[i].area) * host["width"].astype(L) * dt
        check(
            abs(np.dot(W, implemented[0][i].astype(L) - host["friction_rate"])) <= L(".01"),
            "original provisional work precision",
        )
        rate_prime = rate_tangent[i]
        work_error = sum(exact(w) * (exact(r) - t) for w, r, t in zip(W, rate_prime, independent_rates[i]))
        check(
            abs(work_error) <= mp.mpf(".01")
            and all(
                abs(exact(r) - t) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(t)
                for r, t in zip(rate_prime, independent_rates[i])
            ),
            "independent integrated and layered provisional work derivative",
        )
        closed = [q[side + "_rate_tangent"] for q in lead_rates]
        schedule_prime = np.stack((*closed, 4 * rate_prime - sum(closed)))
        check(
            np.max(abs(np.mean(schedule_prime, axis=0) - rate_prime))
            <= 500 * np.finfo(float).eps * np.max(abs(rate_prime)),
            "conservative derivative of the staged work schedule",
        )
        fixed = np.stack([arrays(q["columns"][i]["solver_inputs"])["friction_rate"] for q in retained[0]["leads"]])
        check(
            same(host["source_schedule"][:3] - host["eke_rate"], fixed)
            and np.all(host["source_schedule"] - host["eke_rate"] >= 0),
            "same nonnegative work in each phase",
        )
        direction = inherited[i]
        check(np.all(direction["EKE"] == 0), "no derivative of fixed eddy-energy donor")
        energy_prime = direction["energy"]
        tracer_prime = np.stack((direction["T"], direction["S"]))
        shear_prime = direction["preceding_shear"]
        weights = np.asarray(L(rho) * L(initial[i].area) * host["width"].astype(L) * tr, dtype=float)
        n = len(host["h"])
        binary_inputs = snapshot("inputs", host)
        used = (
            "high",
            "low",
            "mu",
            "kh",
            "h",
            "d",
            "pressure",
            "width",
            "bg",
            "energy",
            "preceding_shear",
            "source_rate",
            "source_schedule",
            "dt_mom",
            "dt_tracer",
            "gravity",
            "rho0",
            "ck",
            "ce",
            "mxl_min",
            "mu_floor",
            "mu_max",
            "alpha_tke",
        )
        inputs = {key: jnp.asarray(host[key]) for key in used}

        def evaluate(q, beta):
            opening_tracer = inputs["high"] + beta * jnp.asarray(tracer_prime)
            mu = inputs["mu"] * jnp.exp(q[:n])
            kh = jnp.concatenate((inputs["kh"][:-1] * jnp.exp(q[n:]), jnp.zeros(1, dtype=q.dtype)))
            cn = _increments(
                opening_tracer,
                inputs["low"],
                jnp.stack((kh, kh)),
                inputs["h"],
                inputs["d"],
                jnp.repeat(inputs["dt_tracer"], 2),
            )
            stability = _stability(
                opening_tracer,
                inputs["low"],
                cn["high"],
                cn["low"],
                inputs["pressure"],
                inputs["d"],
                inputs["gravity"],
                inputs["rho0"],
            )
            N = stability["Nmid"]
            ratio = inputs["dt_tracer"] / inputs["dt_mom"]
            source = inputs["source_rate"] + beta * jnp.asarray(rate_prime)
            scheduled = inputs["source_schedule"] + beta * jnp.asarray(schedule_prime)
            incoming = inputs["energy"] + beta * jnp.asarray(energy_prime)
            bg = inputs["bg"]
            phase_fractions = jnp.minimum(1.0, jnp.min(scheduled[:, :-1] / (ratio * bg[:-1] * N[:-1]), axis=1))
            phase_fractions = jnp.where(
                phase_fractions < 1, phase_fractions * (1 - 8 * jnp.finfo(q.dtype).eps), phase_fractions
            )
            fraction = jnp.min(phase_fractions)
            conductance = inputs["alpha_tke"] * (mu[1:] + mu[:-1]) / 2 / inputs["h"][1:]
            upper = conductance / inputs["width"][:-1]
            lower = conductance / inputs["width"][1:]
            diagonal = jnp.zeros_like(N).at[:-1].add(-upper).at[1:].add(-lower)
            Q = jnp.diag(diagonal) + jnp.diag(upper, 1) + jnp.diag(lower, -1)
            M = jnp.zeros_like(N)

            def phase(energy, rate, funding):
                return preceding_event(
                    N,
                    Q,
                    M,
                    bg,
                    funding,
                    ratio,
                    energy,
                    inputs["preceding_shear"] + beta * jnp.asarray(shear_prime),
                    inputs["h"],
                    rate,
                    inputs["dt_mom"] / 4,
                    inputs["ck"],
                    inputs["ce"],
                    inputs["mxl_min"],
                    inputs["mu_floor"],
                    inputs["mu_max"],
                )

            E = incoming
            records = []
            for j in range(4):
                item = phase(E, scheduled[j], phase_fractions[j])
                E = item["end"]
                records.append(item)
            means = {key: sum(val[key] for val in records) / 4 for key in ("mean", "mean_mu", "mean_kh", "heat")}
            event = {f"phase{j}_{key}": val for j, item in enumerate(records) for key, val in item.items()}
            event.update(
                status=jnp.max(jnp.stack([t["status"] for t in records])),
                continuous_branch_certified=jnp.all(jnp.stack([t["continuous_branch_certified"] for t in records])),
            )
            out = dict(end=E, **means)
            out.update(
                N=N,
                Nold=stability["Nold"],
                Nnew=stability["Nnew"],
                M=M,
                Q=Q,
                fraction=fraction,
                phase_fractions=phase_fractions,
                source0=source,
                residual=jnp.concatenate((jnp.log(means["mean_mu"] / mu), jnp.log(means["mean_kh"][:-1] / kh[:-1]))),
                work=jnp.vdot(jnp.asarray(weights), N * means["mean_kh"]),
                cn_delta=cn["delta"],
                cn_high=cn["high"],
                cn_low=cn["low"],
                input_mu=mu,
                input_kh=kh,
                incoming_energy=incoming,
            )
            return out, event

        size = 2 * n - 1
        q0 = jnp.zeros(size, dtype=jnp.float64)
        beta0 = jnp.float64(0)
        report["stage"] = "implicit-derivative"
        save()

        def product(q, beta, dq, dbeta):
            return jax.jvp(evaluate, (q, beta), (dq, dbeta), has_aux=True)

        compiled_product = jax.jit(product).lower(q0, beta0, q0, beta0).compile()
        columns = []
        base = None
        for column in range(size + 1):
            dq = jnp.asarray(np.eye(size)[column]) if column < size else q0
            dbeta = beta0 if column < size else jnp.float64(1)
            state, tangent, trace = map(host_tree, compiled_product(q0, beta0, dq, dbeta))
            report["native_JVP_products"] += 1
            if base is None:
                base = state
                check(
                    all(
                        np.array_equal(trace[f"phase{j}_segment_count"], stored_event[f"phase{j}_segment_count"])
                        for j in range(4)
                    )
                    and bool(trace["continuous_branch_certified"]),
                    "same actual events in each original provisional phase",
                )
                report["base"] = snapshot("base", base)
                report["trace"] = snapshot("base-events", trace)
                check(
                    int(trace["status"]) == 0 and np.max(np.abs(base["residual"])) <= 1e-13, "verified derivative base"
                )
                check(
                    all(
                        same(base[k], known[k])
                        for k in ("N", "M", "Q", "cn_high", "cn_low", "cn_delta", "input_mu", "input_kh")
                    ),
                    "identical finite-step preparation at derivative base",
                )
                check(
                    abs(L(base["work"]) - L(known["work"]) + L(physical["independent_observer_work_error_J"]))
                    <= L(".01"),
                    "original independent baseline work precision",
                )
            else:
                check(all(np.array_equal(base[k], value) for k, value in state.items()), "same derivative base")
            columns.append(tangent)
        partial = columns.pop()
        jacobian = {k: np.stack([x[k] for x in columns], axis=-1) for k in base}
        J = jacobian["residual"]
        qbeta = np.linalg.solve(J, -partial["residual"])
        prediction = {k: partial[k] + np.tensordot(jacobian[k], qbeta, axes=([-1], [0])) for k in base}
        condition = np.linalg.cond(J, np.inf)
        eps = np.finfo(float).eps
        correction = abs(np.dot(jacobian["work"].astype(L), np.linalg.solve(J, -base["residual"]).astype(L)))
        check(
            condition * (size * eps / (1 - size * eps)) < 0.002
            and correction <= L(".01")
            and np.max(np.abs(prediction["residual"])) <= 1e-13,
            "original implicit derivative accuracy",
        )
        report.update(
            implicit_derivative=snapshot("implicit-derivative", prediction),
            linear_system=snapshot("linear-system", dict(J=J, qbeta=qbeta)),
            condition_inf=float(condition),
            inverse_residual_work_estimate_J=float(correction),
        )

        report["stage"] = "independent scheduled variation"
        endpoints = arrays(physical["CN_reference"])
        phase_results = []
        phase_tangents = []
        phase_stats = []
        incoming = [exact(x) for x in host["energy"]]
        direction = [exact(x) for x in energy_prime]
        for phase in range(4):
            phase_host = dict(host, source_rate=host["source_schedule"][phase])
            reference, variation, setup = prepare_reference(
                phase_host, qbeta, endpoints, G, schedule_prime[phase], tracer_prime
            )
            variation["lagged_shear"] = list(map(exact, shear_prime))
            # Tracer geometry and stratification come from one full-interval implicit solve.
            # Physical phase boundaries are fixed in time.
            reference.update(total=exact(host["dt_mom"]) / 4, energy=incoming)
            variation["energy"] = direction
            phase_event = {
                k.removeprefix(f"phase{phase}_"): v for k, v in trace.items() if k.startswith(f"phase{phase}_")
            }
            p, t, stats = event_reference(reference, variation, phase_event)
            report["independent_CN_tangent_solves"] += setup["MP_CN_tangent_solves"]
            report["independent_phase_variations"] += 1
            check(
                stats["maximum_event_continuity_gap"] <= 1e-13 and stats["minimum_event_transversality"] > 0,
                "original event continuity and transversality within each phase",
            )
            check(
                abs(exact(base["phase_fractions"][phase]) - reference["fraction"]) <= mp.mpf("1e-13")
                and abs(exact(prediction["phase_fractions"][phase]) - variation["fraction"]) <= mp.mpf("1e-13"),
                "independent background funding and its derivative",
            )
            incoming, direction = p["end"], t["end"]
            phase_results.append(p)
            phase_tangents.append(t)
            phase_stats.append(dict(**setup, **stats))
        p = dict(end=incoming)
        tangent = dict(end=direction)
        for key in ("mean", "mean_mu", "mean_kh", "heat"):
            p[key] = [sum(x) / 4 for x in zip(*(phase[key] for phase in phase_results))]
            tangent[key] = [sum(x) / 4 for x in zip(*(phase[key] for phase in phase_tangents))]
        for key in ("end", "mean", "mean_mu", "mean_kh", "heat"):
            check(
                all(
                    abs(exact(x) - y) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(y)
                    for x, y in zip(prediction[key], tangent[key])
                ),
                "independent scheduled derivative " + key,
            )
        work_ref = sum(
            exact(weights[j]) * (variation["N"][j] * p["mean_kh"][j] + reference["N"][j] * tangent["mean_kh"][j])
            for j in range(n)
        )
        residual_ref = [tangent["mean_mu"][j] / p["mean_mu"][j] - exact(qbeta[j]) for j in range(n)] + [
            tangent["mean_kh"][j] / p["mean_kh"][j] - exact(qbeta[n + j]) for j in range(n - 1)
        ]
        work_error = float(exact(prediction["work"]) - work_ref)
        check(
            abs(work_error) <= 0.01 and max(map(abs, residual_ref)) <= mp.mpf("1e-13"),
            "original independent tracer work and linearized residual",
        )
        flow = dt * (
            prediction["Q"].astype(L) @ base["mean"].astype(L) + base["Q"].astype(L) @ prediction["mean"].astype(L)
        )
        mixing = tr * (
            prediction["input_kh"].astype(L) * base["N"].astype(L)
            + base["input_kh"].astype(L) * prediction["N"].astype(L)
        )
        heat = dt * prediction["heat"].astype(L)
        opening = energy_prime.astype(L)
        credit = dt / 4 * np.sum(schedule_prime.astype(L), axis=0)
        ending = prediction["end"].astype(L)
        bank = ending - opening - credit - flow + mixing + heat
        bank_scale = np.max(abs(ending) + abs(opening) + abs(credit) + abs(flow) + abs(mixing) + abs(heat))
        check(np.max(abs(bank)) <= 500 * L(eps) * bank_scale, "original differentiated layer energy budget")
        positive = arrays(signed[i]["accepted"])
        for field in ("end", "Nnew", "mean_mu", "mean_kh", "work", "cn_delta"):
            secant = (positive[field].astype(L) - known[field].astype(L)) / 0.001
            expected = prediction[field]
            check(
                np.max(abs(secant - expected)) <= 1e-8 + 0.002 * np.max(abs(expected)),
                "retained positive actual provisional derivative " + field,
            )
        forecast_direction = snapshot(
            "phase-input-derivatives",
            dict(
                stratification=prediction["N"],
                transport=prediction["Q"],
                initial_energy=energy_prime,
                phase_rate=schedule_prime,
                phase_fraction=prediction["phase_fractions"],
                preceding_shear=shear_prime,
            ),
        )
        report["columns"].append(
            dict(
                side=side,
                inputs=binary_inputs,
                forecast_phase_direction=forecast_direction,
                phases=phase_stats,
                outputs=report["implicit_derivative"],
                linear_system=report["linear_system"],
                slope_J=float(prediction["work"]),
                independent_work_slope_error_J=work_error,
                differentiated_local_budget_max=float(np.max(abs(bank))),
            )
        )
        save()
        del compiled_product
        jax.clear_caches()

    check(
        report["independent_face_systems"] == 5
        and report["native_JVP_products"] == 42
        and report["independent_phase_variations"] == 8
        and report["independent_CN_tangent_solves"] == 16
        and report["physical_roots"] == 0,
        "bounded independent native forecast derivative",
    )
    report.update(
        status="verified",
        stage="complete",
        provisional_forecast_tangent_verified=True,
        scope="Complete second provisional four-phase forecast using the inherited full state and all three independently checked carries. The derivative of the eight dense viscosity windows and final corrected trajectory remains separate.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "beta", "physical_roots", "momentum_stages", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
