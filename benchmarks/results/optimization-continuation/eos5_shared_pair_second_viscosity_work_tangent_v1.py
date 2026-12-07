"""Verify second-interval viscosity windows and corrected momentum using carried velocity directions."""
from dataclasses import replace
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
STEM = "eos5-shared-pair-second-viscosity-work-tangent-v1"
SP = B / (STEM + "-specification.json")
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(SP.read_text())
L = np.longdouble
report = dict(
    status="running",
    stage="admission",
    checks=[],
    physical_roots=0,
    native_split_products=0,
    MP_half_windows=0,
    MP_exponentials=0,
    native_momentum_products=0,
    MP_face_systems=0,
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


def varies(value, reference):
    return all(
        abs(exact(x) - y) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(y)
        for x, y in zip(np.asarray(value).flat, reference)
    )


def split(args, direction):
    def moments(N, Q, fraction, energy, shear, rate):
        left, right = integrate_preceding_shear_halves(
            N, Q, args[2], args[3], fraction, args[5], energy, shear, args[8], rate, *args[10:]
        )
        return tuple(tuple(piece[k] for k in MOMENT_FIELDS) for piece in (left, right)), (left, right)

    inputs = tuple(args[i] for i in (0, 1, 4, 6, 7, 9))
    return jax.jvp(moments, inputs, direction, has_aux=True)


def forecast_viscosity(entry, proof):
    host, accepted, trace = (arrays(entry[k]) for k in ("solver_inputs", "accepted", "accepted_event"))
    derivative = arrays(proof["forecast_phase_direction"])
    full = arrays(proof["outputs"])
    n = len(host["energy"])
    dt = float(host["dt_mom"]) / 4
    ratio = float(host["dt_tracer"]) / float(host["dt_mom"])
    mp_matrix = lambda a: mp.matrix([list(map(exact, row)) for row in a])
    states = list(map(exact, host["energy"]))
    slopes = list(map(exact, derivative["initial_energy"]))
    E, dE = host["energy"], derivative["initial_energy"]
    means, dmeans, oracle_means, oracle_dmeans = [], [], [], []
    averaged = {key: [] for key in MOMENT_FIELDS[1:]}
    for phase in range(4):
        label = f"phase{phase}_"
        source = host["source_schedule"][phase]
        fraction = accepted["phase_fractions"][phase]
        check(same(E, trace[label + "energy_path"][0]), "same incoming energy at retained phase")
        args = tuple(
            jnp.asarray(v, dtype=jnp.float64)
            for v in (
                accepted["N"],
                accepted["Q"],
                accepted["M"],
                host["bg"],
                fraction,
                ratio,
                E,
                host["preceding_shear"],
                host["h"],
                source,
                dt,
                host["ck"],
                host["ce"],
                host["mxl_min"],
                host["mu_floor"],
                host["mu_max"],
            )
        )
        rate = derivative["phase_rate"][phase]
        df = derivative["phase_fraction"][phase]
        direction = tuple(
            jnp.asarray(x)
            for x in (
                derivative["stratification"],
                derivative["transport"],
                df,
                dE,
                derivative["preceding_shear"],
                rate,
            )
        )
        _, dot, sides = jax.tree.map(np.asarray, split(args, direction))
        report["native_split_products"] += 1
        base = dict(
            n=n,
            N=list(map(exact, accepted["N"])),
            M=list(map(exact, accepted["M"])),
            Q=mp_matrix(accepted["Q"]),
            bg=list(map(exact, host["bg"])),
            fraction=exact(fraction),
            ratio=exact(ratio),
            lagged_shear=list(map(exact, host["preceding_shear"])),
            eke_rate=list(map(exact, source)),
            total=exact(dt) / 2,
            ck=exact(host["ck"]),
            ce=exact(host["ce"]),
            mu_floor=exact(host["mu_floor"]),
        )
        perturbation = dict(
            N=list(map(exact, derivative["stratification"])),
            M=[mp.mpf(0)] * n,
            Q=mp_matrix(derivative["transport"]),
            fraction=exact(df),
            lagged_shear=list(map(exact, derivative["preceding_shear"])),
            rate=list(map(exact, rate)),
        )
        phase_crossings = []
        for i, (side, values) in enumerate(zip(sides, dot)):
            d = dict(zip(MOMENT_FIELDS, values))
            check(
                int(side["status"]) == 0 and bool(side["continuous_branch_certified"]),
                "native subwindow admitted on original physical branch",
            )
            phase_crossings.extend(np.cumsum(side["segment_dt"][: int(side["segment_count"]) - 1]) + i * dt / 2)
            p, t, stats = reference(dict(base, energy=states), dict(perturbation, energy=slopes), side)
            report["MP_half_windows"] += 1
            report["MP_exponentials"] += stats["MP_augmented_exponentials"]
            check(
                stats["maximum_event_continuity_gap"] <= 1e-13
                and stats["minimum_event_transversality"] > 0
                and all(varies(side[k], p[k]) and varies(d[k], t[k]) for k in MOMENT_FIELDS),
                "independent subwindow continuity and all moment derivatives",
            )
            terms = (
                d["end"].astype(L),
                -dE.astype(L),
                -L(dt / 2) * rate.astype(L),
                -L(dt / 2)
                * (
                    accepted["Q"].astype(L) @ d["mean"].astype(L)
                    + derivative["transport"].astype(L) @ side["mean"].astype(L)
                ),
                L(dt / 2 * ratio)
                * (
                    accepted["N"].astype(L) * d["mean_kh"].astype(L)
                    + derivative["stratification"].astype(L) * side["mean_kh"].astype(L)
                ),
                L(dt / 2) * d["heat"].astype(L),
            )
            check(
                np.max(abs(sum(terms))) <= 500 * np.finfo(float).eps * np.max(sum(map(abs, terms))),
                "original derivative budget for available energy",
            )
            means.append(side["mean_mu"])
            dmeans.append(d["mean_mu"])
            oracle_means.append(p["mean_mu"])
            oracle_dmeans.append(t["mean_mu"])
            for key in averaged:
                averaged[key].append(d[key])
            E, dE = side["end"], d["end"]
            states, slopes = p["end"], t["end"]
        expected = np.cumsum(trace[label + "segment_dt"][: int(trace[label + "segment_count"]) - 1])
        check(
            len(phase_crossings) == len(expected)
            and np.allclose(phase_crossings, expected, rtol=1e-11, atol=1e-12)
            and same(E, trace[label + "end"]),
            "split preserves physical crossing times and ending energy",
        )
    check(
        same(dE, full["end"]) and all(same(np.mean(v, axis=0), full[k]) for k, v in averaged.items()),
        "all subwindow derivatives recombine into the verified four-phase forecast",
    )
    return means, dmeans, oracle_means, oracle_dmeans


def moving_faces(faces, initial, dt):
    params = [
        dict(
            h=f.thickness,
            d=f.spacing,
            sides=[dict(column=s.column, offset=s.offset, viscosity=s.exterior_viscosity) for s in f.sides],
            owners=[
                dict(column=s.column, offset=s.offset, weight=f.area / (2 * initial[s.column].area))
                for s in f.sides
                if s.column is not None
            ],
        )
        for f in faces
    ]
    sizes = tuple(len(c.energy) for c in initial)

    @jax.jit
    def advance(u, nu, du, dnu):
        def momentum(velocity, viscosity):
            rates, increments = allocate_face_power(
                viscosity, [dict(f, u=v) for f, v in zip(params, velocity)], dt, sizes
            )
            return rates, tuple(v + inc for v, inc in zip(velocity, increments))

        return jax.jvp(momentum, (u, nu), (du, dnu))

    return advance


def independent_momentum(face, old, old_dot, viscosity, viscosity_dot, dt):
    n = len(old)
    matrix, matrix_dot = mp.eye(n), mp.matrix(n)
    for k, (nu, dnu, dz) in enumerate(zip(viscosity, viscosity_dot, face.spacing)):
        for target, mu in ((matrix, nu), (matrix_dot, dnu)):
            c = exact(dt) * mu / exact(dz)
            a, b = c / exact(face.thickness[k]), c / exact(face.thickness[k + 1])
            target[k, k] += a
            target[k, k + 1] -= a
            target[k + 1, k] -= b
            target[k + 1, k + 1] += b
    new = mp.lu_solve(matrix, old)
    new_dot = mp.lu_solve(matrix, old_dot - matrix_dot * new)
    rate = []
    for j, (nu, dnu, dz) in enumerate(zip(viscosity, viscosity_dot, face.spacing)):
        s0, s1 = (old[j + 1] - old[j]) / exact(dz), (new[j + 1] - new[j]) / exact(dz)
        ds0, ds1 = (old_dot[j + 1] - old_dot[j]) / exact(dz), (new_dot[j + 1] - new_dot[j]) / exact(dz)
        rate.append(dnu * s1 * (s0 + s1) / 2 + nu * (ds1 * (s0 + s1) + s1 * (ds0 + ds1)) / 2)
    return new, new_dot, rate


def allocated_shear(faces, initial, velocity, derivative, opening_direction, *, high_precision=False):
    zeros = (lambda n: mp.matrix(n, 1)) if high_precision else (lambda n: np.zeros(n, dtype=L))
    cast = exact if high_precision else L
    output = [zeros(len(c.energy)) for c in initial]
    kinematics = [zeros(len(c.energy)) for c in initial]
    for face, u, dv, dv0 in zip(faces, velocity, derivative, opening_direction):
        for side in face.sides:
            if side.column is None:
                continue
            i, offset = side.column, side.offset
            weight = cast(face.area) / (2 * cast(initial[i].area))
            for j, spacing in enumerate(face.spacing):
                d = cast(spacing)
                s = (cast(face.velocity[j + 1]) - cast(face.velocity[j]) + cast(u[j + 1]) - cast(u[j])) / (2 * d)
                ds = (cast(dv0[j + 1]) - cast(dv0[j]) + cast(dv[j + 1]) - cast(dv[j])) / (2 * d)
                output[i][offset + j] += weight * s * s
                kinematics[i][offset + j] += 2 * weight * s * ds
    return output, kinematics


def check_work(initial, faces, order, forecast, accepted, positive, rho, opening_direction):
    dt = 900 / 8
    W = [L(rho) * L(c.area) * L(dt) * c.width.astype(L) for c in initial]
    primal = tuple(jnp.asarray(f.velocity) for f in faces)
    dot = tuple(jnp.asarray(v) for v in opening_direction)
    previous = [mp.matrix(list(map(exact, f.velocity))) for f in faces]
    previous_dot = [mp.matrix(list(map(exact, v))) for v in opening_direction]
    known, changed = (arrays(x["mechanical"]) for x in (accepted, positive))
    base_velocity, plus_velocity = (arrays(x["velocity"]) for x in (accepted, positive))
    schedule, exact_schedule = [[], []], [[], []]
    step = moving_faces(faces, initial, dt)
    for k in range(8):
        viscosity, dnu, oracle, oracle_dnu = map(tuple, zip(*(tuple(p[k] for p in row) for row in forecast)))
        (rates, primal), (tangent, dot) = step(
            primal, tuple(map(jnp.asarray, viscosity)), dot, tuple(map(jnp.asarray, dnu))
        )
        report["native_momentum_products"] += 1
        global_rates = [mp.matrix(len(c.energy), 1) for c in initial]
        for j, f in enumerate(faces):

            def side_inputs(side, level):
                if side.column is None:
                    return exact(side.exterior_viscosity[level]), mp.mpf(0)
                level += side.offset
                return oracle[side.column][level], oracle_dnu[side.column][level]

            pair = [
                tuple(sum(p) / 2 for p in zip(*(side_inputs(s, i) for s in f.sides))) for i in range(len(f.spacing))
            ]
            nu, dnu_face = zip(*pair) if pair else ((), ())
            u, du, power = independent_momentum(f, previous[j], previous_dot[j], nu, dnu_face, dt)
            report["MP_face_systems"] += 1
            check(varies(primal[j], u) and varies(dot[j], du), "independent carried velocity and derivative")
            previous[j], previous_dot[j] = u, du
            for side in f.sides:
                if side.column is not None:
                    weight = exact(f.area) / (2 * exact(initial[side.column].area))
                    for i, v in enumerate(power, side.offset):
                        global_rates[side.column][i] += weight * v
        for i, side in enumerate(("west", "east")):
            r, dr = map(np.asarray, (rates[i], tangent[i]))
            check(
                same(r, known[side][k])
                and np.all(r >= 0)
                and abs(np.dot(W[i], r.astype(L) - known[side][k])) <= L(".01")
                and varies(dr, global_rates[i])
                and abs(sum(exact(w) * (exact(d) - a) for w, d, a in zip(W[i], dr, global_rates[i]))) <= mp.mpf(".01"),
                "original phased physical work and its independently differentiated layer allocation",
            )
            schedule[i].append(dr)
            exact_schedule[i].append(global_rates[i])

    primal, dot = jax.tree.map(np.asarray, (primal, dot))
    start_names = [f"{a}-{x}-{y}" for a, x, y in order]
    base_shear, dshear = allocated_shear(faces, initial, primal, dot, opening_direction)
    _, oracle_dshear = allocated_shear(faces, initial, previous, previous_dot, opening_direction, high_precision=True)
    carry = {}
    for name, u, du in zip(start_names, primal, dot):
        finite = (plus_velocity[name].astype(L) - base_velocity[name].astype(L)) / L(".001")
        check(
            same(u, base_velocity[name]) and np.max(abs(finite - du)) <= 1e-8 + 0.002 * np.max(abs(du)),
            "original endpoints and retained positive velocity response",
        )
        carry[name + "_velocity"] = base_velocity[name]
        carry[name + "_velocity_tangent"] = np.asarray(du)
    conserved = [mp.mpf(0)] * 2
    for f, u, du, dv0 in zip(faces, previous, previous_dot, opening_direction):
        loss = (
            exact(rho)
            * exact(f.area)
            * sum(
                exact(h) * (exact(old) * exact(d_old) - new * d_new)
                for h, old, d_old, new, d_new in zip(f.thickness, f.velocity, dv0, u, du)
            )
        )
        for side in f.sides:
            if side.column is not None:
                conserved[side.column] += loss / 2
    for i, side in enumerate(("west", "east")):
        root, pos = (arrays(x["columns"][i]["solver_inputs"]) for x in (accepted, positive))
        dr = np.stack(schedule[i])
        assert len(dr) == 8
        accuracy = 1e-8 + 0.002 * np.max(abs(dr))
        finite = (changed[side] - known[side]) / L(".001")
        integrated = sum(np.dot(W[i], row.astype(L)) for row in dr)
        loss_error = abs(exact(integrated) - conserved[i])
        finite_joules = sum(np.dot(W[i], row) for row in finite)
        check(
            loss_error <= mp.mpf(".01")
            and abs(finite_joules - integrated) <= L("1e-8") + L(".002") * abs(integrated)
            and np.max(abs(finite - dr)) <= accuracy,
            "telescope differentiated retained work and recover actual positive response",
        )
        finite_shear = (pos["outgoing_shear"] - root["outgoing_shear"]) / 0.001
        check(
            same(base_shear[i], root["outgoing_shear"])
            and varies(dshear[i], oracle_dshear[i])
            and np.max(abs(finite_shear - dshear[i])) <= 1e-8 + 0.002 * np.max(abs(dshear[i])),
            "corrector carries verified opening-to-closing shear",
        )
        carry[side + "_phase_rate_tangent"] = dr
        carry[side + "_rate_tangent"] = np.mean(dr, axis=0)
        carry[side + "_shear_tangent"] = np.asarray(dshear[i], dtype=float)
        report.setdefault("column_work", {})[side] = dict(
            slope_J=float(integrated),
            independent_loss_error_J=float(loss_error),
            positive_secant_J=float(finite_joules),
        )
    return carry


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
    import importlib.util

    name = "benchmarks.ad_demos.prepared_pair"
    pinned = importlib.util.spec_from_file_location(name, checked(SPEC["unchanged_pair_module"]))
    pair_module = importlib.util.module_from_spec(pinned)
    sys.modules[name] = pair_module
    pinned.loader.exec_module(pair_module)
    from benchmarks.ad_demos.prepared_pair import Column, Side, WetFace, _face_work

    from benchmarks.ad_demos.prepared_column_events import integrate_preceding_shear_halves, MOMENT_FIELDS
    from eos5_column_reference_v2 import exact
    from eos5_carried_event_variation_v1 import event_reference as reference
    from eos5_shared_face_linear_momentum_v1 import allocate_face_power
    import jax
    import jax.numpy as jnp

    split = jax.jit(split)

    mp.mp.dps = 80
    settings = load(SPEC["historical_parent"])["response_settings"]
    previous_shear = load(SPEC["prior_shear"])
    fields = (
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
        archive = {k: z[k] for k in fields}
    check(previous_shear["native_friction_handoff_verified"], "same accepted initial shear")
    past_shear = arrays(previous_shear["handoff"])["preceding_shear_squared"]
    initial, faces, order = initial_state(archive, past_shear, ((29, 5), (30, 5)), settings, 0.0)
    first = load(SPEC["first"])
    second = load(SPEC["second"])
    audit = load(SPEC["cumulative"])
    earlier = load(SPEC["first_corrected_tangent"])
    provisional = load(SPEC["provisional_tangent"])
    replay = load(SPEC["native_work_replay"])
    check(
        first["prospective_first_horizon_verified"]
        and audit["two_interval_reconciled_and_verified"]
        and earlier["independent_paired_finite_check"]["verified"]
        and provisional["provisional_forecast_tangent_verified"]
        and replay["native_work_replacement_verified"],
        "unchanged second coarse prospective roots and native work",
    )
    carried = arrays(earlier["first_interval_carry"]["mechanical"])
    faces = [replace(f, velocity=carried[f"{a}-{x}-{y}_velocity"]) for f, (a, x, y) in zip(faces, order)]
    opening_direction = tuple(carried[f"{a}-{x}-{y}_velocity_tangent"] for a, x, y in order)
    nominal, positive = (second["cases"][k]["coarse"]["new_intervals"][0] for k in ("0.0", "0.001"))
    products = []
    for record, proof in zip(nominal["forecast"], provisional["columns"]):
        label = proof["side"]
        report["stage"] = "viscosity_windows_" + label
        assert np.all(arrays(record["accepted"])["M"] == 0)
        products.append(forecast_viscosity(record, proof))
        inventory = {k: np.asarray(v) for k, v in zip(("viscosity", "tangent"), products[-1][:2])}
        report.setdefault("viscosity_windows", {})[label] = snapshot("viscosity-and-direction", inventory)
        jax.clear_caches()

    label = "corrected"
    report["stage"] = "final_momentum_work"
    carry = check_work(initial, faces, order, products, nominal, positive, settings["rho_0"], opening_direction)
    report["mechanical_carry"] = snapshot("kinematic-directions", carry)
    check(
        report["native_split_products"] == 8
        and report["MP_half_windows"] == 16
        and report["native_momentum_products"] == 8
        and report["MP_face_systems"] == 40
        and report["physical_roots"] == 0,
        "bounded original intervals and active faces",
    )
    report.update(status="verified", stage="complete", split_forecast_work_tangent_verified=True, interval=2)
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "column_work", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
