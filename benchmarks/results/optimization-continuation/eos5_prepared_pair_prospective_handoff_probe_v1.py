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
STEM = "eos5-prepared-pair-prospective-handoff-probe-v1"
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

    report["stage"] = "negative first corrected work and state"
    archived = negative["cases"]["-0.001"]["coarse"]["intervals"]
    negative_first, negative_second = archived
    columns, faces, order = initial_state(source, lag, ((29, 5), (30, 5)), settings, -0.001)
    advanced = solve_prospective(columns, faces, settings, 900.0, 43200.0)
    for fresh, stored in zip(advanced["leads"], negative_first["leads"], strict=True):
        compare_roots(fresh, stored["columns"])
    compare_roots(advanced["forecast"], negative_first["forecast"])
    compare_roots(advanced["corrected"], negative_first["columns"])
    report["physical_roots"] = 10
    report["momentum_stages"] = 13
    output_names = ("cn_high", "cn_low", "end", "Nnew", "work")

    def difference(actual, original):
        delta = abs(np.asarray(actual, dtype=L) - np.asarray(original, dtype=L))
        return dict(
            exact=np.array_equal(actual, original), changed=int(np.count_nonzero(delta)), maximum=float(np.max(delta))
        )

    expected_work = arrays(negative_first["mechanical"])
    expected_end = arrays(negative_first["velocity"])
    measured = dict()
    snapshots = {}
    for side, co, original, following, rate, result in zip(
        ("west", "east"),
        advanced["columns"],
        negative_first["columns"],
        negative_second["leads"][0]["columns"],
        advanced["schedule"],
        advanced["corrected"],
        strict=True,
    ):
        saved, following_state = arrays(original["endpoint"]), arrays(following["solver_inputs"])
        check(
            all(np.array_equal(saved[k], following_state[k]) for k in ("high", "low", "energy", "preceding_shear")),
            "archived handoff itself is exact",
        )
        fields = {
            k: getattr(co, k) for k in ("high", "low", "energy", "preceding_shear", "stratification", "eddy_energy")
        }
        references = dict(saved, stratification=arrays(original["accepted"])["Nnew"], eddy_energy=saved["EKE"])
        measured[side] = dict(
            carried={k: difference(v, references[k]) for k, v in fields.items()},
            ordered_friction=difference(rate, expected_work[side]),
            total_source=difference(
                result["inputs"]["source_schedule"], arrays(original["solver_inputs"])["source_schedule"]
            ),
        )
        snapshots.update({side + "_" + k: v for k, v in fields.items()})
        snapshots[side + "_friction"] = rate
    check(
        all(
            np.array_equal(face.velocity, expected_end[f"{axis}-{x}-{y}"])
            for face, (axis, x, y) in zip(advanced["faces"], order)
        ),
        "exact staggered velocity at disputed handoff",
    )
    report["actual_handoff"] = snapshot("carried-state", snapshots)
    report["measurements"] = measured
    save()
    new_columns, new_faces = advanced["columns"], advanced["faces"]
    viscosity = tuple(prepared_pair._viscosity(c.energy, c.stratification, c.thickness, settings) for c in new_columns)
    initial_next_work = prepared_pair._face_work(new_columns, new_faces, viscosity, 225.0, settings["rho_0"])
    for i, side in enumerate(("west", "east")):
        saved = arrays(negative_second["leads"][0]["columns"][i]["solver_inputs"])
        measured[side]["following_lead_friction"] = difference(
            initial_next_work["rates"][i].astype(float), saved["friction_rate"]
        )
    save()
    report["stage"] = "replay western final solve with exact archived work"
    west = negative_first["columns"][0]
    stored_input = arrays(west["solver_inputs"])
    original_output = arrays(west["accepted"])
    work = dict(
        shear=(stored_input["outgoing_shear"],),
        assigned=(stored_input["resolved_face_loss_J"],),
        bounds=(stored_input["resolved_face_roundoff_J"],),
    )
    replay = prepared_pair._solve_column(
        columns[0], (900.0, 43200.0), settings, expected_work["west"], work, 0, (stored_input["mu"], stored_input["kh"])
    )
    report["physical_roots"] += 1
    compare_roots((replay,), (west,))
    check(
        np.array_equal(stored_input["source_schedule"], replay["inputs"]["source_schedule"])
        and len(replay["trials"]) <= 16,
        "frozen original work reaches the replayed root unchanged",
    )
    report["work_only_replay"] = {k: difference(replay["output"][k], original_output[k]) for k in output_names}
    report["work_only_replay_result"] = snapshot("fixed-work-root", replay["output"])
    report["scope"] = "The first original negative sign only. Exact original scientific replay checks remain separate."
    check(report["physical_roots"] == report["completed_column_solves"] == 11, "bounded intervention")
    report.update(status="verified", stage="complete", handoff_discriminator_verified=True)
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "physical_roots", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
