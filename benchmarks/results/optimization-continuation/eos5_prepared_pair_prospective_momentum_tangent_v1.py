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
STEM = "eos5-prepared-pair-prospective-momentum-tangent-v1"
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
    from dataclasses import replace
    from benchmarks.ad_demos.prepared_pair import Column, Side, WetFace, _face_work, solve_momentum_tangent

    settings = load(SPEC["historical_parent"])["response_settings"]
    shear = load(SPEC["prior_shear"])
    check(shear["native_friction_handoff_verified"], "same original coastal pair and preceding shear")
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
    cols, faces, order = initial_state(archive, lag, ((29, 5), (30, 5)), settings, 0.0)
    prior = load(SPEC["previous_interval"])["first_interval_carry"]
    experiment = load(SPEC["first_quarter"])
    check(
        experiment["prospective_carried_lead_verified"] and experiment["interval"] == 2 and experiment["lead"] == 1,
        "original independently verified momentum tangent for this quarter",
    )
    fields = arrays(prior["mechanical"])
    keys = [f"{a}-{x}-{y}" for a, x, y in order]
    faces = [replace(f, velocity=fields[k + "_velocity"]) for f, k in zip(faces, keys, strict=True)]
    base_and_change = [arrays(col["carry"]) for col in prior["columns"]]
    viscosity, viscosity_direction = (
        tuple(col[key] for col in base_and_change) for key in ("viscosity", "viscosity_tangent")
    )
    opening = tuple(fields[k + "_velocity_tangent"] for k in keys)
    expected = arrays(experiment["mechanical_carry"])
    duration = 225.0
    rho = settings["rho_0"]
    report["stage"] = "staggered momentum tangent"
    save()
    actual = solve_momentum_tangent(cols, faces, viscosity, duration, velocity=opening, viscosity=viscosity_direction)
    base = _face_work(cols, faces, viscosity, duration, rho)
    second = load(SPEC["second"])
    held = second["cases"]["0.0"]["coarse"]["new_intervals"][0]["leads"][0]["columns"]
    work_errors = {}
    for i, side in enumerate(("west", "east")):
        physical = arrays(held[i]["solver_inputs"])
        check(
            same(base["rates"][i], physical["friction_rate"]) and same(base["shear"][i], physical["outgoing_shear"]),
            "same original resolved momentum calculation in " + side,
        )
        rates = actual["rates"][i]
        shear = actual["shear"][i]
        check(
            same(rates, expected[side + "_rate_tangent"]) and same(shear, expected[side + "_shear_tangent"]),
            "independent layer friction and squared-shear directions in " + side,
        )
        weights = L(rho) * L(cols[i].area) * cols[i].width.astype(L) * L(duration)
        allocated = np.dot(weights, rates.astype(L) - expected[side + "_rate_tangent"].astype(L))
        check(abs(allocated) <= L(".01"), "original independent work precision for " + side)
        work_errors[side] = float(allocated)
    for v, d, k in zip(base["velocity"], actual["velocity"], keys, strict=True):
        check(
            np.array_equal(v, expected[k + "_velocity"]) and same(d, expected[k + "_velocity_tangent"]),
            "same carried staggered velocities and independent tangent",
        )
    snapshot_fields = {k + "_velocity_tangent": d for k, d in zip(keys, actual["velocity"], strict=True)}
    for i, side in enumerate(("west", "east")):
        snapshot_fields[side + "_rate_tangent"] = actual["rates"][i]
        snapshot_fields[side + "_shear_tangent"] = actual["shear"][i]
    report["mechanical_carry"] = snapshot("momentum-and-work-tangent", snapshot_fields)
    report.update(
        status="verified",
        stage="complete",
        reusable_momentum_tangent_verified=True,
        independent_work_errors_J=work_errors,
        tangent_calls=1,
        no_new_outer_roots=True,
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
