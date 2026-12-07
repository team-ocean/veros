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
STEM = "eos5-prepared-pair-prospective-signed-v2"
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


def check_live_state(root, fields):
    check(
        all(np.array_equal(root["inputs"][key], value) for key, value in fields.items()),
        "the live state reaches the next tracer solve exactly",
    )


def initial_fields(column):
    return dict(high=column.high, low=column.low, energy=column.energy, preceding_shear=column.preceding_shear)


def resulting_fields(root):
    return dict(
        high=root["output"]["cn_high"],
        low=root["output"]["cn_low"],
        energy=root["output"]["end"],
        preceding_shear=root["inputs"]["outgoing_shear"],
    )


def check_transfer(step, columns):
    opening = tuple(map(initial_fields, columns))
    available = opening
    for lead in step["leads"]:
        for root, previous in zip(lead, available, strict=True):
            check_live_state(root, previous)
        available = tuple(map(resulting_fields, lead))
    for roots in (step["forecast"], step["corrected"]):
        for root, previous in zip(roots, opening, strict=True):
            check_live_state(root, previous)
    for root, column in zip(step["corrected"], step["columns"], strict=True):
        check(
            all(np.array_equal(value, initial_fields(column)[key]) for key, value in resulting_fields(root).items())
            and np.array_equal(column.stratification, root["output"]["Nnew"])
            and np.array_equal(column.eddy_energy, root["eddy_energy"]),
            "the accepted correction transfers the entire state exactly",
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
    proof = load(SPEC["east_rounding_attribution"])
    check(
        proof["east_friction_representation_verified"], "frozen archive comparison distinction independently resolved"
    )
    negative = load(SPEC["negative"])
    known = load(SPEC["baseline_proof"])
    check(
        negative["negative_trajectory_verified"] and known["verified"],
        "archived signed physical roots and reusable nominal path",
    )
    cases = {
        -0.001: negative["cases"]["-0.001"]["coarse"]["intervals"],
        0.001: [first["cases"]["0.001"]["coarse"][0], second["cases"]["0.001"]["coarse"]["new_intervals"][0]],
    }
    report["certified_intervals"] = []
    for beta, original in cases.items():
        columns, faces, order = initial_state(source, lag, ((29, 5), (30, 5)), settings, beta)
        for number, archived in enumerate(original, 1):
            label = f"{beta:+.3f}-{number}"
            report["stage"] = label
            save()
            step = solve_prospective(columns, faces, settings, 900.0, 43200.0)
            check_transfer(step, columns)
            report["physical_roots"] += sum(map(len, step["leads"])) + len(step["forecast"]) + len(step["corrected"])
            report["momentum_stages"] += 12
            for roots, saved in zip(step["leads"], archived["leads"], strict=True):
                compare_roots(roots, saved["columns"])
            compare_roots(step["forecast"], archived["forecast"])
            compare_roots(step["corrected"], archived["columns"])
            work = arrays(archived["mechanical"])
            velocity = arrays(archived["velocity"])
            for side, rate, column, record in zip(
                ("west", "east"), step["schedule"], step["columns"], archived["columns"]
            ):
                expected = arrays(record["endpoint"])
                for f, g in (
                    ("high", "high"),
                    ("low", "low"),
                    ("energy", "energy"),
                    ("eddy_energy", "EKE"),
                    ("preceding_shear", "preceding_shear"),
                ):
                    check(same(getattr(column, f), expected[g]), "verifiable complete carried field " + side + "/" + f)
                check(same(rate, work[side]), "same ordered mechanical source per layer " + side)
                weights = L(settings["rho_0"]) * L(column.area) * column.width.astype(L) * L(900.0 / 8)
                check(
                    max(abs((rate.astype(L) - work[side]) @ weights)) <= L(".01"),
                    "original work precision in every momentum update",
                )
            check(
                all(abs(step["full_work"][k] - L(work[k])) <= L(".01") for k in ("union", "exterior"))
                and np.all(abs(step["full_work"]["assigned"] - work["assigned"]) <= L(".01")),
                "independent physical work allocation closes for the pair and exterior",
            )
            check(
                all(np.array_equal(f.velocity, velocity[f"{a}-{x}-{y}"]) for f, (a, x, y) in zip(step["faces"], order)),
                "exact archived staggered velocities carry to the next physical interval",
            )
            check(
                all(
                    np.array_equal(f.velocity, u)
                    for f, u in zip(step["faces"], step["full_work"]["velocity"], strict=True)
                ),
                "the resolved velocity passed to the next interval is exact",
            )
            state = {}
            for side, column in zip(("west", "east"), step["columns"], strict=True):
                state.update({f"{side}_{key}": value for key, value in initial_fields(column).items()})
                state[f"{side}_stratification"] = column.stratification
                state[f"{side}_eddy_energy"] = column.eddy_energy
            state.update({f"{a}-{x}-{y}": f.velocity for f, (a, x, y) in zip(step["faces"], order, strict=True)})
            report.setdefault("live_carries", {})[label] = snapshot("verified-carry", state)
            columns, faces = step["columns"], step["faces"]
            report["certified_intervals"].append(
                dict(
                    beta=beta,
                    interval=number,
                    total_mixing_work_J=sum(float(r["output"]["work"]) for r in step["corrected"]),
                )
            )
            del step
            save()
            jax.clear_caches()
    check(
        report["physical_roots"] == 40 and report["momentum_stages"] == 48,
        "bounded four original signed corrected advances",
    )
    report.update(
        status="verified", stage="complete", reusable_pair_signed_verified=True, exact_live_carry_verified=True
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "physical_roots", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
