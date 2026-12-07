"""Propagate inherited velocity, tracer and shear sensitivities through the next prospective quarter."""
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
STEM = "eos5-shared-pair-lead3-carried-tangent-v1"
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
    from benchmarks.ad_demos.prepared_pair import _face_work, _viscosity
    import jax
    import jax.numpy as jnp

    def host_tree(values):
        return {k: np.asarray(v).copy() for k, v in values.items()}

    from eos5_column_reference_v2 import exact
    from eos5_shared_face_linear_momentum_v1 import allocate_face_power
    from eos5_carried_tracer_variation_v1 import prepare_reference
    from eos5_carried_event_variation_v1 import event_reference

    active = load(SPEC["first_horizon"])
    check(active["prospective_first_horizon_verified"], "verified physical paired first forecast")
    eps = L(np.finfo(float).eps)
    report.update(native_JVP_products=0, independent_face_systems=0, columns=[])

    origin, initial_faces, order = initial_state(archive, past_shear, indices, settings, 0.0)
    lead = SPEC["lead"]
    check(lead in (2, 3), "next genuinely carried prospective forecast")
    prior = load(SPEC["verified_predecessor"])
    if lead == 2:
        check(prior["first_prospective_lead_tangent_verified"], "independent first lead carry")
    else:
        check(prior["prospective_carried_lead_verified"] and prior["lead"] == 2, "independent second lead carry")
    old_mechanical = arrays(prior["mechanical_carry"])
    carry = [arrays(r["carry"]) for r in prior["columns"]]
    all_roots = [active["cases"][b]["coarse"][0]["leads"] for b in ("0.0", "0.001")]
    incoming = all_roots[0][lead - 2]["columns"]
    baseline, signed = (r[lead - 1]["columns"] for r in all_roots)
    hosts = [arrays(e["solver_inputs"]) for e in baseline]
    changed = [arrays(e["solver_inputs"]) for e in signed]
    initial = []
    for c, x, h in zip(origin, incoming, hosts):
        ep, physics = arrays(x["endpoint"]), arrays(x["accepted"])
        check(
            all(np.array_equal(h[k], ep[k]) for k in ("high", "low", "energy", "preceding_shear")),
            "actual predecessor end is the next complete physical opening",
        )
        initial.append(
            replace(
                c,
                high=ep["high"],
                low=ep["low"],
                energy=ep["energy"],
                eddy_energy=ep["EKE"],
                preceding_shear=ep["preceding_shear"],
                stratification=physics["Nnew"],
            )
        )
    rho = settings["rho_0"]
    dt, tr = L(225), L(10800)
    check(
        all(float(h["dt_mom"]) == 225 and float(h["dt_tracer"]) == 10800 for h in hosts), "same original quarter clocks"
    )
    if lead == 2:
        base_mu = tuple(_viscosity(x.energy, x.stratification, x.thickness, settings) for x in origin)
        accepted_face_velocity = _face_work(origin, initial_faces, base_mu, float(dt), rho)["velocity"]
        report["momentum_base_replays"] = 1
    else:
        accepted_face_velocity = tuple(old_mechanical[f"{a}-{i}-{j}_velocity"] for a, i, j in order)
        report["momentum_base_replays"] = 0
    faces = [replace(f, velocity=u) for f, u in zip(initial_faces, accepted_face_velocity)]
    prior_velocity = tuple(old_mechanical[f"{a}-{i}-{j}_velocity_tangent"] for a, i, j in order)
    coeff = tuple(_viscosity(c.energy, c.stratification, c.thickness, settings) for c in initial)
    check(
        all(same(v, x["viscosity"]) for v, x in zip(coeff, carry)), "verified primal viscosity is carried to the faces"
    )
    coeff_tangent = tuple(x["viscosity_tangent"] for x in carry)
    sizes = tuple(len(c.energy) for c in initial)
    report["lead"] = lead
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
        applied = tuple(jnp.asarray(v) + beta * jnp.asarray(d) for v, d in zip(coeff, coeff_tangent))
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
                sum(
                    exact(coeff_tangent[s["column"]][s["offset"] + k]) / 2
                    for s in face["sides"]
                    if s["column"] is not None
                )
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
    for i, h in enumerate(hosts):
        check(
            same(implemented[0][i], h["friction_rate"]) and same(implemented[2][i], h["outgoing_shear"]),
            "reconstruct original carried forecast face work and squared shear before differentiation",
        )
        Wt = L(h["rho0"]) * L(initial[i].area) * h["width"].astype(L) * dt
        check(
            abs(np.dot(Wt, implemented[0][i].astype(L) - h["friction_rate"])) <= L(".01"),
            "original integrated kinetic work corrected by geometry",
        )
        for actual, ref_values in ((rate_tangent[i], independent_rates[i]), (shear_tangent[i], independent_shear[i])):
            check(
                all(
                    abs(exact(a) - b) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(b) for a, b in zip(actual, ref_values)
                ),
                "independent phase work and carried shear layer derivative",
            )
        mismatch = sum(exact(w) * (exact(d) - r) for w, d, r in zip(Wt, rate_tangent[i], independent_rates[i]))
        check(abs(mismatch) <= mp.mpf(".01"), "original independent integrated mechanical derivative")
        material = (changed[i]["friction_rate"] - h["friction_rate"]) / 0.001
        check(
            np.max(abs(material - rate_tangent[i])) <= 1e-8 + 0.002 * np.max(abs(rate_tangent[i])),
            "new actual positive finite directional work",
        )
    label = f"lead{lead}"
    mechanical = {}
    saved_primal = _face_work(initial, faces, coeff, float(dt), rho)
    report["momentum_base_replays"] += 1
    for (axis, x, y), value, dv in zip(order, saved_primal["velocity"], velocity_tangent):
        name = f"{axis}-{x}-{y}"
        mechanical[name + "_velocity"] = value
        mechanical[name + "_velocity_tangent"] = dv
    for i, side in enumerate(("west", "east")):
        mechanical[side + "_shear_tangent"] = shear_tangent[i]
        mechanical[side + "_rate_tangent"] = rate_tangent[i]
    report["mechanical_carry"] = snapshot("kinematic-directions", mechanical)

    for i, entry in enumerate(baseline):
        side = ("west", "east")[i]
        label = f"lead{lead}-" + side
        report["side"] = side
        col = {"physical": entry}
        host = hosts[i]
        known = arrays(entry["accepted"])
        host.update(mu=known["input_mu"], kh=known["input_kh"])
        weights = np.asarray(L(rho) * L(initial[i].area) * host["width"].astype(L) * tr, dtype=float)
        inherited = carry[i]
        energy_prime = inherited["energy"]
        tracer_prime = np.stack((inherited["T"], inherited["S"]))
        shear_prime = inherited["preceding_shear"]
        check(np.all(inherited["EKE"] == 0), "zero derivative of fixed supported donor")
        rate_prime = rate_tangent[i]
        lagged_shear = host["preceding_shear"]
        n = len(host["h"])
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
            incoming = inputs["high"] + beta * jnp.asarray(tracer_prime)
            mu = inputs["mu"] * jnp.exp(q[:n])
            kh = jnp.concatenate((inputs["kh"][:-1] * jnp.exp(q[n:]), jnp.zeros(1, dtype=q.dtype)))
            cn = _increments(
                incoming,
                inputs["low"],
                jnp.stack((kh, kh)),
                inputs["h"],
                inputs["d"],
                jnp.repeat(inputs["dt_tracer"], 2),
            )
            stability = _stability(
                incoming,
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
            bg = inputs["bg"]
            fraction = jnp.minimum(1.0, jnp.min(source[:-1] / (ratio * bg[:-1] * N[:-1])))
            fraction = jnp.where(fraction < 1, fraction * (1 - 8 * jnp.finfo(q.dtype).eps), fraction)
            conductance = inputs["alpha_tke"] * (mu[1:] + mu[:-1]) / 2 / inputs["h"][1:]
            upper = conductance / inputs["width"][:-1]
            lower = conductance / inputs["width"][1:]
            diagonal = jnp.zeros_like(N).at[:-1].add(-upper).at[1:].add(-lower)
            Q = jnp.diag(diagonal) + jnp.diag(upper, 1) + jnp.diag(lower, -1)
            M = jnp.zeros_like(N)
            event = preceding_event(
                N,
                Q,
                M,
                bg,
                fraction,
                ratio,
                inputs["energy"] + beta * jnp.asarray(energy_prime),
                inputs["preceding_shear"] + beta * jnp.asarray(shear_prime),
                inputs["h"],
                source,
                inputs["dt_mom"],
                inputs["ck"],
                inputs["ce"],
                inputs["mxl_min"],
                inputs["mu_floor"],
                inputs["mu_max"],
            )
            out = {key: event[key] for key in ("end", "mean", "mean_mu", "mean_kh", "heat")}
            out.update(
                N=N,
                Nold=stability["Nold"],
                Nnew=stability["Nnew"],
                M=M,
                Q=Q,
                fraction=fraction,
                source0=source,
                residual=jnp.concatenate((jnp.log(event["mean_mu"] / mu), jnp.log(event["mean_kh"][:-1] / kh[:-1]))),
                work=jnp.vdot(jnp.asarray(weights), N * event["mean_kh"]),
                cn_delta=cn["delta"],
                cn_high=cn["high"],
                cn_low=cn["low"],
                input_mu=mu,
                input_kh=kh,
                incoming_energy=inputs["energy"],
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
                    abs(L(base["work"]) - L(known["work"]) + L(col["physical"]["independent_observer_work_error_J"]))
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
        endpoints = arrays(col["physical"]["CN_reference"])
        reference_base, variation, diagnostics = prepare_reference(host, qbeta, endpoints, G, rate_prime, tracer_prime)
        reference_base["lagged_shear"] = [exact(x) for x in lagged_shear]
        variation["energy"] = [exact(x) for x in energy_prime]
        variation["lagged_shear"] = list(map(exact, shear_prime))
        primal, tangent, event_stats = event_reference(reference_base, variation, trace)
        report["independent_variation"] = dict(**diagnostics, **event_stats)
        report["independent_moment_tangents"] = snapshot(
            "80-digit-tangents", {k: np.asarray([str(x) for x in values]) for k, values in tangent.items()}
        )
        for key in ("end", "mean", "mean_mu", "mean_kh", "heat"):
            check(
                all(
                    abs(exact(x) - y) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(y)
                    for x, y in zip(prediction[key], tangent[key])
                ),
                "independent coupled derivative " + key,
            )
        work_ref = sum(
            exact(weights[j])
            * (variation["N"][j] * primal["mean_kh"][j] + reference_base["N"][j] * tangent["mean_kh"][j])
            for j in range(n)
        )
        residual_ref = [tangent["mean_mu"][j] / primal["mean_mu"][j] - exact(qbeta[j]) for j in range(n)] + [
            tangent["mean_kh"][j] / primal["mean_kh"][j] - exact(qbeta[n + j]) for j in range(n - 1)
        ]
        report["independent_work_derivative_error_J"] = float(exact(prediction["work"]) - work_ref)
        check(
            abs(exact(prediction["work"]) - work_ref) <= mp.mpf(".01")
            and max(map(abs, residual_ref)) <= mp.mpf("1e-13")
            and event_stats["maximum_event_continuity_gap"] <= 1e-13
            and event_stats["minimum_event_transversality"] > 0,
            "independent work, implicit residual and event checks",
        )
        flow = dt * (
            prediction["Q"].astype(L) @ base["mean"].astype(L) + base["Q"].astype(L) @ prediction["mean"].astype(L)
        )
        mixing = tr * (
            prediction["input_kh"].astype(L) * base["N"].astype(L)
            + base["input_kh"].astype(L) * prediction["N"].astype(L)
        )
        heat = dt * prediction["heat"].astype(L)
        bank = prediction["end"].astype(L) - energy_prime.astype(L) - dt * rate_prime.astype(L) - flow + mixing + heat
        bank_scale = np.max(
            abs(prediction["end"].astype(L))
            + abs(energy_prime.astype(L))
            + abs(dt * rate_prime.astype(L))
            + abs(flow)
            + abs(mixing)
            + abs(heat)
        )
        check(
            np.max(abs(bank)) <= 500 * L(eps) * bank_scale,
            "original differentiated energy budget with one new work source",
        )

        end_delta = prediction["cn_high"] + prediction["cn_low"]
        for series, expected in zip(end_delta, variation["cn"]):
            check(
                all(abs(exact(x) - y) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(y) for x, y in zip(series, expected)),
                "independent carried temperature and salinity directions",
            )

        def viscosity(E, N):
            raw = host["ck"] * jnp.sqrt(2.0) * jnp.sqrt(E) / jnp.sqrt(N) * jnp.sqrt(E)
            return jnp.maximum(host["mu_floor"], raw)

        e, N = map(jnp.asarray, (base["end"], base["Nnew"]))
        pE, pN = map(jnp.asarray, (prediction["end"], prediction["Nnew"]))
        mu, dmu = map(np.asarray, jax.jvp(viscosity, (e, N), (pE, pN)))
        for j in range(n):
            power = exact(host["ck"]) * primal["end"][j] * mp.sqrt(2 / exact(base["Nnew"][j]))
            slope = power * (tangent["end"][j] / primal["end"][j] - variation["Nnew"][j] / (2 * exact(base["Nnew"][j])))
            if power < exact(host["mu_floor"]):
                slope = mp.mpf(0)
            check(
                abs(exact(dmu[j]) - slope) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(slope),
                "original independent carried viscosity branch derivative",
            )
        perturbed = arrays(signed[i]["accepted"])
        for f in ("end", "Nnew", "mean_mu", "mean_kh", "work", "cn_delta"):
            delta = (perturbed[f].astype(L) - known[f].astype(L)) / 0.001
            expected = prediction[f].astype(L)
            check(
                np.max(abs(delta - expected)) <= 1e-8 + 0.002 * np.max(abs(expected)),
                "retained positive directional check of the actual carried quarter " + f,
            )
        report["columns"].append(
            dict(
                side=side,
                root=entry["accepted"],
                derivative=report["implicit_derivative"],
                linear_system=report["linear_system"],
                carry=snapshot(
                    "tracer-carry-direction",
                    dict(
                        T=end_delta[0],
                        S=end_delta[1],
                        N=prediction["Nnew"],
                        energy=prediction["end"],
                        viscosity=mu,
                        viscosity_tangent=dmu,
                        preceding_shear=shear_tangent[i],
                        EKE=np.zeros_like(dmu),
                    ),
                ),
                work_derivative_error_J=report["independent_work_derivative_error_J"],
            )
        )
        save()
        jax.clear_caches()
    check(
        report["native_JVP_products"] == 42
        and report["independent_face_systems"] == 5
        and report["physical_roots"] == report["momentum_stages"] == 0,
        "bounded actual subsequent carried tangent",
    )
    report.update(
        status="verified",
        stage="complete",
        prospective_carried_lead_verified=True,
        scope="Independent carried-quarter verification on the original coarse clock. Incoming trajectory variations affect face momentum, heat, salt, turbulence, work and shear before the next carry.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "beta", "physical_roots", "momentum_stages", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
