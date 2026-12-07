"""Verify full corrected momentum work and the two rates entering each tracer correction."""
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
STEM = "eos5-shared-full-work-tangent-v1"
SP = B / (STEM + "-specification.json")
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(SP.read_text())
start = time.perf_counter()
L = np.longdouble
EPS = L(np.finfo(float).eps)
report = dict(
    status="running", checks=[], directional_products=0, native_face_groups=0, independent_systems=0, physical_roots=0
)


def ref(q):
    q = Path(q)
    return dict(path=str(q), sha256=hashlib.sha256(q.read_bytes()).hexdigest())


def checked(v):
    assert ref(v["path"]) == v, v["path"]
    return Path(v["path"])


def load(v):
    return json.loads(checked(v).read_text())


def arrays(v):
    with np.load(checked(v), allow_pickle=False) as z:
        return dict(z)


def save():
    report["seconds"] = time.perf_counter() - start
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(condition, name):
    report["checks"].append(dict(name=name, passed=bool(condition)))
    save()
    assert condition, name


try:
    checked(SPEC["producer"])
    for v in SPEC["sources"]:
        checked(v)
    config = checked(SPEC["configuration"])
    fn = next(n for n in ast.parse(config.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "configure")
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(config), "exec"), globals())
    configure("cpu")
    import jax
    import jax.numpy as jnp

    sys.path.insert(0, SPEC["mpmath_path"])
    import mpmath as mp
    from eos5_column_reference_v2 import exact
    from eos5_shared_face_linear_momentum_v1 import allocate_face_power

    mp.mp.dps = 80
    case = load(SPEC["bilateral"])
    first = load(SPEC["initial_stage"])
    check(
        case["bilateral_scheduled_energy_verified"] and first["shared_face_work_verified"],
        "unchanged bilateral carry and half-step source evidence",
    )
    columns = [arrays(c["handoff"]) for c in first["columns"]]
    indices = [tuple(c["index"]) for c in first["columns"]]
    settings = load(SPEC["historical_parent"])["response_settings"]
    dt = 900.0
    rho = settings["rho_0"]
    floor, cap = settings["kappaM_min"], settings["kappaM_max"]
    data = arrays(SPEC["archive"])
    tau = int(data["tau"])
    h_full, d_full = data["dzt"], data["dzw"]
    bottoms = [int(data["kbot"][x, y]) - 1 for x, y in indices]
    check(
        settings["tke_mxl_choice"] == 2 and not settings["enable_partial_cells"],
        "archived complete wet-cell viscosity law",
    )
    squared = np.sqrt(np.maximum(0.0, data["tke"][..., tau]))
    length = np.sqrt(2.0) * squared / np.sqrt(np.maximum(1e-12, data["Nsqr"][..., tau])) * data["maskW"]
    for k in range(len(h_full) - 2, -1, -1):
        length[..., k] = np.minimum(length[..., k], length[..., k + 1] + h_full[k + 1])
    length[..., -1] = np.minimum(length[..., -1], settings["mxl_min"] + h_full[-1])
    for k in range(1, len(h_full)):
        length[..., k] = np.minimum(length[..., k], length[..., k - 1] + h_full[k])
    viscosity = np.maximum(floor, np.minimum(cap, settings["c_k"] * np.maximum(length, settings["mxl_min"]) * squared))
    for i, (x, y) in enumerate(indices):
        check(
            np.array_equal(viscosity[x, y, bottoms[i] :], columns[i]["incoming_viscosity"]),
            "exact verified native applied viscosity",
        )
    midpoint = load(SPEC["midpoint"])
    early = load(SPEC["early_work"])
    full = load(SPEC["full_momentum"]["0.0"])
    check(
        midpoint["bilateral_midpoint_tangent_verified"]
        and early["early_work_tangent_verified"]
        and full["shared_face_work_verified"],
        "original midpoint and full momentum evidence",
    )
    mid = [arrays(c["viscosity"]) for c in midpoint["columns"]]
    corrected = [arrays(c["handoff"]) for c in full["columns"]]
    early_rates = arrays(early["output"])
    average = tuple((c["incoming_viscosity"] + m["viscosity"]) / 2 for c, m in zip(columns, mid))
    for c, m, f, a, diagnostic in zip(columns, midpoint["columns"], full["columns"], average, full["averaged_columns"]):
        check(
            m["index"] == f["index"] == diagnostic["index"] and np.array_equal(a, diagnostic["average"]),
            "exact accepted midpoint average",
        )
    faces = []
    full_ledger = {(f["axis"], *f["index"]): f for f in full["face_ledger"]}
    geometry = {}
    for face in first["face_ledger"]:
        axis = face["axis"]
        x, y = face["index"]
        wet = data["mask" + axis.upper()][x, y]
        if not np.any(wet):
            check(face["loss_J"] == 0, "dry face never contributes to the derivative")
            continue
        k = int(np.argmax(wet))
        check(np.all(wet[k:]), "exact wet face geometry")
        points = ((x, y), (x + 1, y) if axis == "u" else (x, y + 1))
        sides = []
        owners = []
        for a, b in points:
            index = indices.index((a, b)) if (a, b) in indices else None
            sides.append(
                dict(
                    column=index,
                    offset=None if index is None else k - bottoms[index],
                    viscosity=viscosity[a, b, k:-1].copy(),
                )
            )
            if index is not None:
                owners.append(
                    dict(
                        column=index,
                        offset=k - bottoms[index],
                        weight=data["area_" + axis][x, y] / (2 * columns[index]["area"]),
                    )
                )
        check(len(owners) == len(face["owners"]), "unchanged shared ownership")
        u = data[axis][x, y, k:, tau].copy()
        geometry[f"{axis}-{x}-{y}"] = u
        faces.append(
            dict(
                u=u,
                h=h_full[k:],
                d=d_full[k:-1],
                area=data["area_" + axis][x, y],
                sides=sides,
                owners=owners,
                full_work_J=full_ledger[(axis, x, y)]["loss_J"],
                key=(axis, x, y),
            )
        )
    check(len(faces) == 5, "five wet faces and two exact zero dry faces")
    w = columns[0]
    raw = settings["c_k"] * w["energy"] * np.sqrt(2 / w["N"])
    initial_tangent = (np.where(raw > floor, w["incoming_viscosity"], 0.0), np.zeros_like(average[1]))
    average_tangent = tuple((a + m["tangent"]) / 2 for a, m in zip(initial_tangent, mid))
    weights = tuple(rho * c["area"] * c["width"] * dt for c in columns)
    sizes = tuple(len(a) for a in average)

    def full_step(beta):
        coefficients = tuple(jnp.asarray(a) + beta * jnp.asarray(d) for a, d in zip(average, average_tangent))
        return allocate_face_power(coefficients, faces, dt, sizes)

    zero = jnp.float64(0.0)
    primal, variation = jax.jit(lambda x: jax.jvp(full_step, (x,), (jnp.ones_like(x),)))(zero)
    report.update(directional_products=1, native_face_groups=1)
    native_rates = tuple(map(np.asarray, primal[0]))
    native_derivative = tuple(map(np.asarray, variation[0]))
    for i, v in enumerate(native_rates):
        check(
            np.all(v >= 0)
            and np.allclose(v, corrected[i]["friction_rate"], rtol=1e-11, atol=1e-16)
            and abs(np.dot(weights[i].astype(L), v.astype(L) - corrected[i]["friction_rate"])) <= L(".01"),
            "full momentum replay preserves each layer and integrated work",
        )

    independent = [mp.matrix(n, 1) for n in sizes]
    shared_slope = None
    for face, delta, delta_tangent in zip(faces, primal[1], variation[1]):
        east_west = face["sides"]
        averages = []
        variations = []
        for j in range(len(face["d"])):
            coefficients = []
            derivatives = []
            for side in east_west:
                i = side["column"]
                if i is None:
                    coefficients.append(exact(side["viscosity"][j]))
                else:
                    k = side["offset"] + j
                    coefficients.append(exact(average[i][k]))
                    derivatives.append(exact(average_tangent[i][k]))
            averages.append(sum(coefficients) / 2)
            variations.append(sum(derivatives) / 2)
        old = mp.matrix(list(map(exact, face["u"])))
        n = len(old)
        mat, tan = mp.eye(n), mp.matrix(n, n)
        for j in range(n - 1):
            for A, k in ((mat, averages[j]), (tan, variations[j])):
                f = exact(dt) * k / exact(face["d"][j])
                a = f / exact(face["h"][j])
                b = f / exact(face["h"][j + 1])
                A[j, j] += a
                A[j, j + 1] -= a
                A[j + 1, j] -= b
                A[j + 1, j + 1] += b
        new = mp.lu_solve(mat, old)
        direction = mp.lu_solve(mat, -tan * new)
        report["independent_systems"] += 1
        volume = exact(rho) * exact(face["area"])
        source = volume * sum(exact(face["h"][j]) * (old[j] ** 2 - new[j] ** 2) / 2 for j in range(n))
        roundoff = (
            500 * exact(EPS) * volume * sum(exact(face["h"][j]) * (old[j] ** 2 + new[j] ** 2) / 2 for j in range(n))
        )
        check(abs(source - exact(face["full_work_J"])) <= roundoff, "independent resolved face kinetic loss")
        check(
            all(
                abs(exact(float(a)) - b) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(b)
                for a, b in zip(np.asarray(delta_tangent), direction)
            ),
            "independent face velocity derivative",
        )
        if len(face["owners"]) == 2:
            physical = -volume * sum(exact(face["h"][j]) * new[j] * direction[j] for j in range(n))
            native = -volume * sum(
                exact(h) * (u + exact(du)) * exact(ddu)
                for h, u, du, ddu in zip(face["h"], old, np.asarray(delta), np.asarray(delta_tangent))
            )
            check(abs(physical - native) <= mp.mpf(".01"), "independent once-counted shared face work derivative")
            shared_slope = float(native)
        for j in range(n - 1):
            d = exact(face["d"][j])
            s0 = (old[j + 1] - old[j]) / d
            s1 = (new[j + 1] - new[j]) / d
            derivative = (direction[j + 1] - direction[j]) / d
            power = variations[j] * s1 * (s0 + s1) / 2 + averages[j] * derivative * (s0 / 2 + s1)
            for own in face["owners"]:
                independent[own["column"]][own["offset"] + j] += exact(own["weight"]) * power
    for i, v in enumerate(native_derivative):
        check(
            all(abs(exact(a) - b) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(b) for a, b in zip(v, independent[i])),
            "independent layer work derivative",
        )
        check(
            abs(sum(exact(w) * (exact(a) - b) for w, a, b in zip(weights[i], v, independent[i]))) <= mp.mpf(".01"),
            "independent integrated work derivative",
        )

    early_prime = tuple(early_rates[s + "_rate_tangent"] for s in ("west", "east"))
    early_exact = tuple(early_rates[s + "_rate"] for s in ("west", "east"))
    corrected_exact = tuple(c["friction_rate"] for c in corrected)
    late_exact = tuple(2 * f - e for f, e in zip(corrected_exact, early_exact))
    late_prime = tuple(2 * f - e for f, e in zip(native_derivative, early_prime))
    check(all(np.all(v >= 0) for v in late_exact), "nonnegative retained baseline schedule")
    trials = {}
    shared = {}
    for beta in ("0.001", "-0.001"):
        f = load(SPEC["full_momentum"][beta])
        e = load(SPEC["causal_first_half"][beta])
        check(
            f["shared_face_work_verified"] and e["shared_face_work_verified"], "original signed full and early stages"
        )
        full_rates = tuple(arrays(c["handoff"])["friction_rate"] for c in f["columns"])
        early_values = tuple(arrays(c["handoff"])["friction_rate"] for c in e["columns"])
        late_rates = tuple(2 * d - a for d, a in zip(full_rates, early_values))
        check(all(np.all(v >= 0) for v in late_rates), "nonnegative retained signed schedule")
        trials[beta] = (full_rates, late_rates)
        shared[beta] = next(x["loss_J"] for x in f["face_ledger"] if x["shared"])
    shared_fd = (shared["0.001"] - shared["-0.001"]) / 0.002
    check(
        shared_slope is not None and abs(shared_fd - shared_slope) <= 1e-8 + 0.002 * abs(shared_slope),
        "original signed full shared-face work derivative",
    )

    slopes = {}
    for phase, predicted, item, fraction in (("full", native_derivative, 0, 1.0), ("late", late_prime, 1, 0.5)):
        slopes[phase] = []
        for i, (w, v) in enumerate(zip(weights, predicted)):
            finite = (trials["0.001"][item][i] - trials["-0.001"][item][i]) / 0.002
            check(
                np.max(abs(finite - v)) <= 1e-8 + 0.002 * np.max(abs(v)),
                "original signed layerwise rate derivative for " + phase,
            )
            s = np.dot(w.astype(L) * fraction, v.astype(L))
            fd = np.dot(w.astype(L) * fraction, finite.astype(L))
            check(abs(fd - s) <= 1e-8 + 0.002 * abs(s), "original signed integrated work derivative for " + phase)
            slopes[phase].append(float(s))
    f = OUT / "scheduled-work-tangent.npz"
    values = {}
    for i, side in enumerate(("west", "east")):
        for phase, base, direction in (
            ("early", early_exact, early_prime),
            ("full", corrected_exact, native_derivative),
            ("late", late_exact, late_prime),
        ):
            values[side + "_" + phase + "_rate"] = base[i]
            values[side + "_" + phase + "_rate_tangent"] = direction[i]
    np.savez_compressed(f, **values)
    check(
        report["native_face_groups"] == 1
        and report["directional_products"] == 1
        and report["independent_systems"] == 5
        and report["physical_roots"] == 0,
        "bounded full corrected work derivative test",
    )
    report.update(
        status="verified",
        full_work_tangent_verified=True,
        output=ref(f),
        slopes_J=slopes,
        shared_work_slope_J=shared_slope,
        scope="Full causal momentum and both scheduled rates. The final corrected tracer mixing derivatives and original small finite controls remain open.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "full_work_tangent_verified", "slopes_J", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
