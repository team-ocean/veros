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
STEM = "eos5-prepared-pair-prospective-east-carry-v1"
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
        check(
            all(np.array_equal(new["inputs"][key], inputs[key]) for key in ("high", "low", "energy", "preceding_shear"))
            and same(new["inputs"]["source_schedule"], inputs["source_schedule"]),
            "reproduce the actual incoming ocean state and ordered friction sources",
        )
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
    for dependency in SPEC["sources"]:
        checked(dependency)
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
    from benchmarks.ad_demos.prepared_pair import Column, Side, WetFace, solve_prospective
    import ctypes
    import gc
    from functools import wraps
    from benchmarks.ad_demos import prepared_pair

    trim = ctypes.CDLL(None).malloc_trim
    trim.argtypes = [ctypes.c_size_t]
    trim.restype = ctypes.c_int
    original_column_solve = prepared_pair._solve_column

    @wraps(original_column_solve)
    def solve_and_release(*args, **kwargs):
        accepted = original_column_solve(*args, **kwargs)
        jax.clear_caches()
        gc.collect()
        trim(0)
        report["last_root_RSS_MiB"] = process.memory_info().rss / 2**20
        report["completed_column_solves"] += 1
        save()
        return accepted

    import psutil

    process = psutil.Process()
    report["completed_column_solves"] = 0
    prepared_pair._solve_column = solve_and_release

    settings = load(SPEC["historical_parent"])["response_settings"]
    shear = load(SPEC["prior_shear"])
    check(shear["native_friction_handoff_verified"], "original initial shear distribution")
    lag = arrays(shear["handoff"])["preceding_shear_squared"]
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
        source = {key: z[key] for key in fields}
    first, second, audit, taylor = (load(SPEC[key]) for key in ("first", "second", "cumulative", "original_controls"))
    check(
        first["prospective_first_horizon_verified"]
        and audit["two_interval_reconciled_and_verified"]
        and taylor["verified"],
        "independently admitted paired physical baselines",
    )
    negative = load(SPEC["negative"])
    known = load(SPEC["baseline_proof"])
    check(
        negative["negative_trajectory_verified"] and known["verified"],
        "archived signed physical roots and reusable nominal path",
    )

    report["stage"] = "eastern corrected tracer work substitution"
    proof = load(SPEC["handoff_probe"])
    check(proof["handoff_discriminator_verified"], "first negative carry diagnostic")
    native = arrays(proof["actual_handoff"])
    first = negative["cases"]["-0.001"]["coarse"]["intervals"][0]
    target = first["columns"][1]
    fractions = arrays(first["mechanical"])
    inputs = arrays(target["solver_inputs"])
    accepted = arrays(target["accepted"])
    columns, _, _ = initial_state(source, lag, ((29, 5), (30, 5)), settings, -0.001)
    frozen_work = dict(
        shear=(inputs["outgoing_shear"],),
        assigned=(inputs["resolved_face_loss_J"],),
        bounds=(inputs["resolved_face_roundoff_J"],),
    )
    differences = {}
    chosen = {}
    for label, applied in (("archived", fractions["east"]), ("native", native["east_friction"])):
        result = prepared_pair._solve_column(
            columns[1], (900.0, 43200.0), settings, applied, frozen_work, 0, (inputs["mu"], inputs["kh"])
        )
        report["physical_roots"] += 1
        compare_roots((result,), (target,))
        chosen[label] = result
        keys = ("cn_high", "cn_low", "end", "Nnew", "work", "residual")
        differences[label] = {
            key: dict(
                exact=np.array_equal(result["output"][key], accepted[key]),
                maximum=float(np.max(abs(result["output"][key].astype(L) - accepted[key].astype(L)))),
            )
            for key in keys
        }
        save()
    check(
        np.array_equal(chosen["archived"]["inputs"]["source_schedule"], inputs["source_schedule"])
        and all(value["exact"] for value in differences["archived"].values()),
        "archived friction restores the exact stored tracer and turbulence",
    )
    check(
        np.array_equal(chosen["native"]["output"]["cn_low"], native["east_low"])
        and np.array_equal(chosen["native"]["output"]["cn_high"], native["east_high"])
        and not differences["native"]["cn_low"]["exact"],
        "native friction alone recreates the mismatch in the retained compensation",
    )
    check(
        all(differences["native"][f]["exact"] for f in ("cn_high", "end", "Nnew"))
        and differences["native"]["work"]["maximum"] <= 0.01,
        "same resolved density, turbulence and original independent work precision",
    )
    weight = L(settings["rho_0"]) * L(columns[1].area) * columns[1].width.astype(L) * L(900.0 / 8)
    energy_by_phase = (native["east_friction"].astype(L) - fractions["east"].astype(L)) @ weight
    check(
        np.max(abs(energy_by_phase)) <= L(".01")
        and abs(sum(energy_by_phase)) <= L(".01")
        and report["physical_roots"] == report["completed_column_solves"] == 2,
        "unchanged work gate through every phase and combined friction",
    )
    report["intervention"] = differences
    report["absolute_phase_work_delta_J"] = float(np.max(abs(energy_by_phase)))
    report["combined_work_delta_J"] = float(abs(sum(energy_by_phase)))
    report.update(status="verified", stage="complete", east_friction_representation_verified=True)
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "physical_roots", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
