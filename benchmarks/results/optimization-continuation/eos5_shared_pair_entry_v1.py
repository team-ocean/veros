"""Run two independently audited pairs using archive-time state only."""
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
STEM = "eos5-shared-pair-entry-v1"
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

    for beta in (0.0, 0.001):
        report.update(stage="fresh-pair", beta=beta)
        columns, faces, order = initial_state(archive, past_shear, indices, settings, beta)
        save()
        result = solve(columns, faces, settings, 900.0, 43200.0)
        report["momentum_stages"] += 2
        report["physical_roots"] += 4
        # Reference expectations enter only after the independent pair call completes.
        references = SPEC["expected"][str(beta)]
        case = dict(phases={}, whole_patch={}, velocities={})
        report["cases"][str(beta)] = case
        for name, stage in (("early", "early_work"), ("full", "full_work")):
            old = load(references[name + "_momentum"])
            work = result[stage]
            for i, c in enumerate(old["columns"]):
                face = arrays(c["handoff"])
                check(
                    same(work["rates"][i].astype(float), face["friction_rate"])
                    and same(work["shear"][i], face["outgoing_shear"])
                    and abs(work["assigned"][i] - L(face["resolved_face_loss_J"])) <= L(".01"),
                    "original raw friction allocation and outgoing shear",
                )
            check(
                abs(work["union"] - L(old["union_resolved_loss_J"])) <= L(".01")
                and abs(work["exterior"] - L(old["outside_patch_work_J"])) <= L(".01"),
                "once-counted shared and exterior work",
            )
            case["velocities"][name] = snapshot(
                name + "-face-velocities", {f"{a}-{x}-{y}": u for (a, x, y), u in zip(order, work["velocity"])}
            )
        mid = load(references["midpoint"])
        check(
            all(
                same(mu, arrays(c["handoff"])["incoming_viscosity"])
                for mu, c in zip(result["midpoint_viscosity"], mid["columns"])
            ),
            "recomputed causal midpoint viscosity",
        )
        half = load(references["predictor"])
        west = load(references["west"])["cases"][str(beta)]["physical"]
        east = load(references["east"])["cases"][str(beta)]["physical"]
        for name, auditor, expected, work_name in (
            ("predictor", half_audit, [c["physical"] for c in half["columns"]], "early_work"),
            ("corrected", scheduled_audit, [west, east], "full_work"),
        ):
            report["stage"] = "independent " + name
            phases = []
            total = L(0)
            for side, r, c, truth in zip(("west", "east"), result[name], columns, expected):
                label = f"{beta}-{name}-{side}"
                entry, carry = independent_audit(r, c, settings, auditor, G, F, pe)
                compare = arrays(truth["accepted"])
                check(
                    all(
                        same(r["output"][k], compare[k])
                        for k in (
                            "end",
                            "mean",
                            "mean_mu",
                            "mean_kh",
                            "heat",
                            "N",
                            "Nnew",
                            "cn_delta",
                            "cn_high",
                            "cn_low",
                        )
                    ),
                    "same original raw tracer and turbulence fields",
                )
                check(
                    abs(L(r["output"]["work"]) - L(compare["work"])) <= L(".01"), "original signed mixing work replay"
                )
                width = L(settings["rho_0"]) * L(c.area) * c.width.astype(L)
                total += np.dot(
                    width,
                    carry["energy"].astype(L) - c.energy.astype(L) + carry["EKE"].astype(L) - c.eddy_energy.astype(L),
                )
                total += (
                    L(entry["dissipation_J"])
                    - L(entry["nonlinear_pressure_conversion_J"])
                    + L(entry["finite_enthalpy_change_J"])
                )
                phases.append(entry)
            w = result[work_name]
            miss = total - w["union"] + w["exterior"]
            check(abs(miss) <= 2 * L(pe), "original combined physical energy with explicit exterior loss")
            case["whole_patch"][name] = dict(residual_J=float(miss), bound_J=2 * pe)
            case["phases"][name] = phases
            save()
    check(
        report["momentum_stages"] <= 6 and report["physical_roots"] == 8 and report["full_law_ODEs"] == 24,
        "bounded paired roots and independent checks",
    )
    report.update(status="verified", stage="complete", paired_entry_verified=True)
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "beta", "physical_roots", "momentum_stages", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
