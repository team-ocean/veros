"""Locate the observed response miss in resolved shared-face work and its viscosity sampling."""
from pathlib import Path
import ast
import hashlib
import json
import os
import sys
import time
import traceback
import types

import numpy as np

os.environ["JAX_PLATFORMS"] = "cpu"
B = Path(__file__).resolve().parent
STEM = "eos5-shared-pair-time-diagnostic-v2"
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


def independent_audit(result, c, settings, auditor, G, F, pe):
    o, host, trace = (result[k] for k in ("output", "inputs", "event"))
    dt, tr = result["clock"]
    before = dict(
        high=c.high,
        low=c.low,
        energy=c.energy,
        EKE=c.eddy_energy,
        elapsed_source=np.asarray(0.0),
        elapsed_tracer=np.asarray(0.0),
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
            independent, _ = preceding_ode(phase_host, phase_out, method, 6000, lagged_shear=c.preceding_shear)
            report["full_law_ODEs"] += 1
            prefix = "" if count == 1 else f"phase{phase}_"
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
        and float(carry["elapsed_source"]) == dt
        and float(carry["elapsed_tracer"]) == tr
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

    from benchmarks.ad_demos.prepared_pair import _face_work, _viscosity
    from eos5_pair_observation_v1 import endpoints, face_loss

    mp.iv.dps = 60

    one = load(SPEC["coarse_first"])
    two = load(SPEC["coarse_second"])
    fine = load(SPEC["fine_failure"])
    check(
        fine["status"] == "failed"
        and fine["stage"] == "matched-time comparisons"
        and fine["physical_roots"] == 32
        and fine["refined_east_witnesses"] == 8,
        "fully admitted trajectories with a resolved time-response miss",
    )
    rho = settings["rho_0"]
    named = {}
    report.update(stage="native-work-replay", roots=0)
    for beta in (0.0, 0.001):
        key = str(beta)
        columns, faces, order = initial_state(archive, past_shear, indices, settings, beta)
        index = order.index(("u", 29, 5))
        shared = faces[index]
        check(all(s.column is not None for s in shared.sides), "single resolved shared momentum face")
        initial_vel = shared.velocity
        coarse_nodes = [one["cases"][key], two["cases"][key]]
        fine_nodes = fine["cases"][key]["intervals"]
        coarse_ends = [
            arrays(node["velocities"][name])["u-29-5"] for node, name in zip(coarse_nodes, ("full", "corrected"))
        ]
        fine_ends = [arrays(fine_nodes[i]["velocities"])["u-29-5"] for i in (1, 3)]
        actual = {}
        for label, nodes, ends in (("coarse", coarse_nodes, coarse_ends), ("fine", fine_nodes, fine_ends)):
            prior_velocity = initial_vel
            intervals = []
            for i, end in enumerate(ends):
                loss = face_loss(prior_velocity, end, shared.thickness, shared.area, rho) / 2
                low, high = endpoints(loss)
                slices = nodes[i : i + 1] if label == "coarse" else nodes[2 * i : 2 * i + 2]
                east = [node["phases"]["corrected"][1] for node in slices]
                intervals.append(
                    dict(
                        east_face_J=float((low + high) / 2),
                        east_momentum_credit_J=float(sum(L(e["friction_credit_J"]) for e in east)),
                        east_mixing_J=float(sum(L(e["mixing_work_J"]) for e in east)),
                    )
                )
                prior_velocity = end
            actual[label] = intervals

        def viscosity(nodes, phase):
            return tuple(
                _viscosity(q["end"], q["Nnew"], c.thickness, settings)
                for q, c in zip((arrays(x["accepted"]) for x in nodes["phases"][phase]), columns)
            )

        opening = tuple(_viscosity(c.energy, c.stratification, c.thickness, settings) for c in columns)
        mid = viscosity(coarse_nodes[0], "predictor")
        fine_quarter = viscosity(fine_nodes[0], "predictor")
        fine_half = viscosity(fine_nodes[0], "corrected")
        fine_three_quarters = viscosity(fine_nodes[1], "predictor")
        # Average the same coefficients actually used by the two smaller momentum solves.
        sampled = tuple(
            (a + b + c + d) / 4 for a, b, c, d in zip(opening, fine_quarter, fine_half, fine_three_quarters)
        )
        early = _face_work(columns, faces, opening, 450.0, rho)
        report["momentum_stages"] += 1
        candidates = {}
        for label, m in (("midpoint_only", mid), ("diagnostic_fine_sampled", sampled)):
            trial = _face_work(columns, faces, m, 900.0, rho)
            report["momentum_stages"] += 1
            ending = trial["velocity"][index]
            face = face_loss(initial_vel, ending, shared.thickness, shared.area, rho) / 2
            later = [2 * b - a for a, b in zip(early["rates"], trial["rates"])]
            candidates[label] = dict(
                east_credit_J=float(trial["assigned"][1]),
                shared_east_credit_J=float(sum(endpoints(face)) / 2),
                nonnegative_later_work=bool(all(np.all(x >= 0) for x in later)),
                minimum_later_rate_each_column=[float(np.min(x)) for x in later],
            )
        named[key] = dict(actual=actual, candidates=candidates)
        report["cases"][key] = named[key]
        save()
    diagnostics = {}
    for label in ("coarse", "fine"):
        diagnostics[label] = [
            {
                k: named["0.001"]["actual"][label][i][k] - named["0.0"]["actual"][label][i][k]
                for k in named["0.0"]["actual"][label][i]
            }
            for i in range(2)
        ]
    m_coarse, m_fine = (sum(x["east_mixing_J"] for x in diagnostics[k]) for k in ("coarse", "fine"))
    f_coarse, f_fine = (sum(x["east_momentum_credit_J"] for x in diagnostics[k]) for k in ("coarse", "fine"))
    s_coarse, s_fine = (sum(x["east_face_J"] for x in diagnostics[k]) for k in ("coarse", "fine"))
    known_change = abs(
        float(fine["horizons"]["2"]["coarse_effect_J"]) - float(fine["horizons"]["2"]["fine_native_effect_J"])
    )
    check(
        abs(abs(m_coarse - m_fine) - known_change) < 0.01 and abs(s_coarse - s_fine) > 0,
        "same prior resolved time miss and nonzero resolved shared credit change",
    )
    first_coarse = diagnostics["coarse"][0]["east_momentum_credit_J"]
    first_fine = diagnostics["fine"][0]["east_momentum_credit_J"]
    candidates = {}
    for label in ("midpoint_only", "diagnostic_fine_sampled"):
        credit = (
            named["0.001"]["candidates"][label]["east_credit_J"] - named["0.0"]["candidates"][label]["east_credit_J"]
        )
        candidates[label] = dict(
            signed_east_credit_J=credit,
            miss_J=credit - first_fine,
            improvement_fraction=1 - abs(credit - first_fine) / abs(first_coarse - first_fine),
            both_controls_nonnegative=all(named[k]["candidates"][label]["nonnegative_later_work"] for k in named),
        )
    report.update(
        status="verified",
        stage="complete",
        positive_time_miss_localized=True,
        actual_signed=diagnostics,
        candidates=candidates,
        fraction_east_work_gap_on_shared_face=(s_coarse - s_fine) / (f_coarse - f_fine),
        mixing_change_after_rescaling_coarse_by_fine_work_J=m_fine - m_coarse * f_fine / f_coarse,
        scope="Actual face ownership independently verifies the location of the positive time error. The fine-sampled viscosity diagnostic uses future states and does not define a practical method. Momentum-only candidates make no new tracer or time-acceptance claim.",
    )
    check(report["roots"] == 0 and report["momentum_stages"] == 6, "bounded momentum-only observation")
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "beta", "physical_roots", "momentum_stages", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
