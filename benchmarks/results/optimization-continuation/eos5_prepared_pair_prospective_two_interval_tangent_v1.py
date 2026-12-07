"""Replay the original signed control trajectories in the reusable Veros pair."""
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
STEM = "eos5-prepared-pair-prospective-two-interval-tangent-v1"
SP = B / (STEM + "-specification.json")
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(SP.read_text())
L = np.longdouble
report = dict(status="running", stage="admission", checks=[], physical_roots=0, momentum_stages=0)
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


def compare_roots(fresh, saved):
    for new, known in zip(fresh, saved):
        accepted, inputs, event = (arrays(known[p]) for p in ("accepted", "solver_inputs", "accepted_event"))
        check(
            all(
                same(new["output"][key], accepted[key])
                for key in (
                    "end",
                    "mean",
                    "mean_mu",
                    "mean_kh",
                    "heat",
                    "N",
                    "Nnew",
                    "Q",
                    "cn_delta",
                    "cn_high",
                    "cn_low",
                )
            ),
            "reproduce independent tracer, pressure and turbulence moments",
        )
        pieces = ("high", "low", "energy", "preceding_shear", "source_schedule")
        for key in pieces:
            actual = new["inputs"][key]
            expect = inputs[key]
            if not np.array_equal(actual, expect):
                deviations = report.setdefault("archive_representation_differences", {})
                stat = deviations.setdefault(key, dict(comparisons=0, maximum=0.0))
                stat["comparisons"] += 1
                stat["maximum"] = max(stat["maximum"], float(np.max(abs(actual.astype(L) - expect.astype(L)))))
            check(same(actual, expect), f"independent state and friction moment tolerance for {key}")
        fields = [k for k in event if k.endswith(("status", "segment_count", "continuous_branch_certified"))]
        check(
            bool(fields) and all(np.array_equal(new["event"][k], event[k]) for k in fields),
            "reproduce the admitted physical crossing branches",
        )
        check(
            np.max(abs(new["output"]["residual"])) <= 1e-13
            and np.max(
                abs(L(new["output"]["work"]) - L(accepted["work"]) + L(known["independent_observer_work_error_J"]))
            )
            <= L(".01")
            and len(new["trials"]) <= 16,
            "same iteration and independent mixing work limits",
        )


try:
    checked(SPEC["producer"])
    for path in SPEC["sources"]:
        checked(path)
    cfg = checked(SPEC["configuration"])
    fn = next(
        node
        for node in ast.parse(cfg.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "configure"
    )
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(cfg), "exec"), globals())
    sys.path.insert(0, SPEC["worktree"])
    configure("cpu")
    import jax
    from benchmarks.ad_demos.prepared_pair import (
        Column,
        ColumnDirection,
        Side,
        WetFace,
        solve_prospective,
        solve_prospective_tangent,
    )

    settings = load(SPEC["historical_parent"])["response_settings"]
    shear = load(SPEC["prior_shear"])
    check(shear["native_friction_handoff_verified"], "original initial coastal shear")
    lag = arrays(shear["handoff"])["preceding_shear_squared"]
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
        archive = {name: z[name] for name in names}
    columns, faces, order = initial_state(archive, lag, ((29, 5), (30, 5)), settings, 0.0)
    known = load(SPEC["first"])
    accepted = known["cases"]["0.0"]["coarse"][0]
    check(known["prospective_first_horizon_verified"], "same original first physical interval")
    primary = load(SPEC["corrected"])
    check(primary["independent_paired_finite_check"]["verified"], "original opening derivative")
    report["stage"] = "live forward calculation"
    save()
    step = solve_prospective(columns, faces, settings, 900.0, 43200.0)
    report["physical_roots"] = 10
    for actual, original in zip(step["leads"], accepted["leads"], strict=True):
        compare_roots(actual, original["columns"])
    for name, key in (("forecast", "forecast"), ("corrected", "columns")):
        compare_roots(step[name], accepted[key])
    jax.clear_caches()
    report["stage"] = "coupled tangent through live forecast and correction"
    save()
    trajectory = solve_prospective_tangent(
        columns,
        faces,
        settings,
        900.0,
        43200.0,
        step,
        column=tuple(
            ColumnDirection(
                np.zeros_like(c.high),
                np.zeros_like(c.low),
                c.energy if i == 0 else np.zeros_like(c.energy),
                np.zeros_like(c.stratification),
                np.zeros_like(c.preceding_shear),
            )
            for i, c in enumerate(columns)
        ),
        velocity=tuple(np.zeros_like(f.velocity) for f in faces),
    )
    fields = ("end", "mean", "mean_mu", "mean_kh", "heat", "N", "Nnew", "Q", "cn_delta", "work")

    def compare_variation(responses, prior, field_key, stage):
        for actual, stored in zip(responses, prior, strict=True):
            expected = arrays(stored[field_key])
            check(
                all(same(actual[key], expected[key]) for key in fields) and np.max(abs(actual["residual"])) <= 1e-13,
                f"same original implicit tracer variation in {stage}/{stored['side']}",
            )
            old_error = stored.get("work_derivative_error_J", stored.get("independent_work_slope_error_J", 0))
            received = L(actual["work"]) - L(expected["work"]) + L(old_error)
            check(abs(received) <= L(".01"), f"independent work slope in {stage}/{stored['side']}")

    for i, (actual, saved) in enumerate(zip(trajectory["leads"], SPEC["leads"], strict=True), 1):
        prior = load(saved)["columns"]
        key = "derivative" if "derivative" in prior[0] else "outputs"
        compare_variation(actual, prior, key, f"quarter {i}")
    compare_variation(trajectory["forecast"], load(SPEC["forecast"])["columns"], "outputs", "full provisional")
    compare_variation(trajectory["corrected"], primary["first_interval_carry"]["columns"], "outputs", "final corrected")
    known_work = load(SPEC["mechanical"])
    check(known_work["split_forecast_work_tangent_verified"], "same independent changing viscosity and resolved work")
    mechanical = arrays(known_work["mechanical_carry"])
    carry = {}
    for (a, x, y), u in zip(order, trajectory["velocity"], strict=True):
        key = f"{a}-{x}-{y}_velocity_tangent"
        check(same(u, mechanical[key]), "same independent carried staggered velocity direction")
        carry[key] = u
    for i, side in enumerate(("west", "east")):
        key = side + "_phase_rate_tangent"
        rate = trajectory["schedule"][i]
        check(same(rate, mechanical[key]), "same independently verified ordered work directions")
        W = L(settings["rho_0"]) * L(columns[i].area) * columns[i].width.astype(L) * L(900) / 8
        check(
            np.max(abs((rate.astype(L) - mechanical[key].astype(L)) @ W)) <= L(".01"),
            "same original work precision for every corrected momentum update",
        )
        state = trajectory["columns"][i]
        old = arrays(primary["first_interval_carry"]["columns"][i]["carry"])
        check(
            same(state.high + state.low, np.stack((old["T"], old["S"])))
            and all(
                same(getattr(state, key), old[historic])
                for key, historic in (
                    ("energy", "energy"),
                    ("stratification", "N"),
                    ("preceding_shear", "preceding_shear"),
                )
            ),
            "the complete inherited state direction matches the independent calculation",
        )
        for key in ("high", "low", "energy", "stratification", "preceding_shear"):
            carry[f"{side}_{key}"] = getattr(state, key)
    report["complete_carry"] = snapshot("coupled-direction", carry)

    report["stage"] = "second live forward calculation"
    first_coupled = load(SPEC["first_reusable_derivative"])
    check(first_coupled["verified"], "same verified first reusable derivative")
    directions = trajectory["columns"]
    speed = trajectory["velocity"]
    columns, faces = step["columns"], step["faces"]
    report["first_mixing_slopes_J"] = [float(t["work"]) for t in trajectory["corrected"]]
    del step, trajectory
    jax.clear_caches()
    save()

    second_reference = load(SPEC["second_forward"])
    second_baseline = second_reference["cases"]["0.0"]["coarse"]["new_intervals"][0]
    second = solve_prospective(columns, faces, settings, 900.0, 43200.0)
    report["physical_roots"] += 10
    for co, root in zip(columns, second["leads"][0], strict=True):
        check(
            all(
                np.array_equal(getattr(co, name), root["inputs"][name])
                for name in ("high", "low", "energy", "preceding_shear")
            ),
            "actual first ocean state enters the second interval exactly",
        )
    for actual, stored in zip(second["leads"], second_baseline["leads"], strict=True):
        compare_roots(actual, stored["columns"])
    for stage, key in (("forecast", "forecast"), ("corrected", "columns")):
        compare_roots(second[stage], second_baseline[key])
    final_velocity = arrays(second_baseline["velocity"])
    check(
        all(
            np.array_equal(f.velocity, final_velocity[f"{a}-{x}-{y}"])
            for f, (a, x, y) in zip(second["faces"], order, strict=True)
        ),
        "exact native second closing velocity compared with the independent archive",
    )
    jax.clear_caches()
    report["stage"] = "second live coupling with inherited physical directions"
    save()
    second_tangent = solve_prospective_tangent(
        columns, faces, settings, 900.0, 43200.0, second, column=directions, velocity=speed
    )
    for i, (actual, path) in enumerate(zip(second_tangent["leads"], SPEC["second_leads"], strict=True), 1):
        compare_variation(actual, load(path)["columns"], "derivative", f"second quarter {i}")
    compare_variation(
        second_tangent["forecast"], load(SPEC["second_forecast"])["columns"], "outputs", "second full provisional"
    )
    second_corrected = load(SPEC["second_corrected"])
    check(second_corrected["two_positive_corrected_interval_tangent_verified"], "independent complete second variation")
    compare_variation(second_tangent["corrected"], second_corrected["columns"], "outputs", "second final corrected")
    second_momentum = load(SPEC["second_momentum"])
    check(second_momentum["split_forecast_work_tangent_verified"], "independent second mechanical variation")
    reference = arrays(second_momentum["mechanical_carry"])
    final_carry = {}
    for (a, x, y), v in zip(order, second_tangent["velocity"], strict=True):
        key = f"{a}-{x}-{y}_velocity_tangent"
        check(same(v, reference[key]), "independent second closing face velocity direction")
        final_carry[key] = v
    for i, side in enumerate(("west", "east")):
        k = side + "_phase_rate_tangent"
        rate = second_tangent["schedule"][i]
        check(same(rate, reference[k]), "same independent second phased work direction")
        W = L(settings["rho_0"]) * L(columns[i].area) * columns[i].width.astype(L) * L(900) / 8
        series = (rate.astype(L) - reference[k].astype(L)) @ W
        check(
            np.max(abs(series)) <= L(".01") and abs(np.sum(series)) <= L(".01"),
            "independent work precision for every phase and the second interval",
        )
        state = second_tangent["columns"][i]
        old = arrays(second_corrected["columns"][i]["carry"])
        check(
            same(state.high + state.low, np.stack((old["T"], old["S"])))
            and all(
                same(getattr(state, k), old[historic])
                for k, historic in (
                    ("energy", "energy"),
                    ("stratification", "N"),
                    ("preceding_shear", "preceding_shear"),
                )
            ),
            "complete second carried state derivative matches the independent reference",
        )
        for name in ("high", "low", "energy", "stratification", "preceding_shear"):
            final_carry[f"{side}_{name}"] = getattr(state, name)
    report["second_carry"] = snapshot("second-coupled-direction", final_carry)

    from decimal import Decimal, localcontext

    report["stage"] = "actual signed controls and cumulative derivative"
    save()
    negative = load(SPEC["negative"])
    small = load(SPEC["small"])
    admitted = load(SPEC["signed_reference"])
    check(
        admitted["verified"]
        and negative["negative_trajectory_verified"]
        and small["small_controls_and_taylor_verified"],
        "original physical feedback available at every signed scale",
    )
    signed = {
        "0.0": [accepted, second_baseline],
        "-0.001": negative["cases"]["-0.001"]["coarse"]["intervals"],
        "0.001": [
            known["cases"]["0.001"]["coarse"][0],
            second_reference["cases"]["0.001"]["coarse"]["new_intervals"][0],
        ],
    }
    signed.update({r: small["cases"][r]["intervals"] for r in ("-0.0003", "0.0003")})

    def work_interval(key, side, horizons):
        return tuple(
            sum(
                Decimal(signed[key][window]["columns"][side]["independent_density_work_interval_J"][j])
                for window in horizons
            )
            for j in (0, 1)
        )

    def work_difference(a, b):
        return a[0] - b[1], a[1] - b[0]

    def max_abs(v):
        return max(map(abs, v))

    def min_abs(v):
        return Decimal(0) if v[0] <= 0 <= v[1] else min(map(abs, v))

    report["second_mixing_slopes_J"] = [float(t["work"]) for t in second_tangent["corrected"]]
    validation = {}
    eps = Decimal.from_float(float(np.finfo(float).eps))
    with localcontext() as context:
        context.prec = 80
        for i, side in enumerate(("west", "east")):
            slopes = (
                Decimal.from_float(report["first_mixing_slopes_J"][i]),
                Decimal.from_float(report["second_mixing_slopes_J"][i]),
            )
            validation[side] = {}
            for name, windows in (("first", (0,)), ("second", (1,)), ("cumulative", (0, 1))):
                slope = sum(slopes[j] for j in windows)
                baseline = work_interval("0.0", i, windows)
                witness = {}
                for radius in ("0.001", "0.0003"):
                    delta = Decimal(radius)
                    plus, minus = (work_interval(sign + radius, i, windows) for sign in ("", "-"))
                    centered = tuple(x / (2 * delta) - slope for x in work_difference(plus, minus))
                    check(
                        max_abs(centered) <= Decimal("1e-8") + Decimal(".002") * abs(slope),
                        f"original centered mixing-work slope {side}/{name}/{radius}",
                    )
                    for tag, actual, beta in (("positive", plus, delta), ("negative", minus, -delta)):
                        effect = work_difference(actual, baseline)
                        remainder = tuple(x - beta * slope for x in effect)
                        check(
                            min_abs(remainder) > 500 * eps * max_abs(baseline)
                            and max_abs(remainder) <= Decimal(".1") * min_abs(effect),
                            f"original resolved and useful response {side}/{name}/{radius}/{tag}",
                        )
                        witness[(radius, tag)] = remainder
                for direction in ("positive", "negative"):
                    order = (min_abs(witness[("0.001", direction)]) / max_abs(witness[("0.0003", direction)])).ln()
                    order /= (Decimal("0.001") / Decimal("0.0003")).ln()
                    check(order >= Decimal("1.8"), f"original Taylor convergence {side}/{name}/{direction}")
                validation[side][name] = str(slope)
    report["work_sensitivity"] = validation
    check(report["physical_roots"] == 20, "bounded two actual reusable forward and derivative intervals")
    report.update(
        status="verified",
        stage="complete",
        two_live_coupled_interval_derivatives_verified=True,
        full_coupled_products=2,
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
