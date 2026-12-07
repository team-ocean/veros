"""Use native half-window viscosity in all saved work schedules of the prospective pair."""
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
STEM = "eos5-native-viscosity-work-replay-v1"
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
    import importlib.util

    name = "benchmarks.ad_demos.prepared_pair"
    pinned = importlib.util.spec_from_file_location(name, checked(SPEC["unchanged_pair_module"]))
    pair_module = importlib.util.module_from_spec(pinned)
    sys.modules[name] = pair_module
    pinned.loader.exec_module(pair_module)
    from benchmarks.ad_demos.prepared_pair import Column, Side, WetFace, _face_work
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

    import jax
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

    import jax.numpy as jnp
    from benchmarks.ad_demos.prepared_column_events import integrate_preceding_shear_halves

    first = load(SPEC["first"])
    second = load(SPEC["second"])
    audit = load(SPEC["cumulative"])
    derivatives = load(SPEC["derivative_proof"])
    check(
        audit["two_interval_reconciled_and_verified"] and derivatives["native_subwindow_derivatives_verified"],
        "retained trajectories and independent split primitive",
    )
    rho = settings["rho_0"]
    eos = thermodynamics(text)
    limit = L(".01")
    report["phases"] = 0
    report["windows"] = 0

    @jax.jit
    def within_phase(args):
        left, right = integrate_preceding_shear_halves(*args)
        return ((left["status"], left["mean_mu"], left["end"]), (right["status"], right["mean_mu"], right["end"]))

    for beta in (0.0, 0.001):
        key = str(beta)
        columns, original_faces, order = initial_state(archive, past_shear, indices, settings, beta)
        report["cases"][key] = case = {}
        for clock in ("coarse", "fine"):
            accepted = [*first["cases"][key][clock], *second["cases"][key][clock]["new_intervals"]]
            faces = original_faces
            case[clock] = steps = []
            for stage, window in enumerate(accepted, 1):
                report.update(stage=f"{clock} corrected work window {stage}", beta=beta)
                save()
                profiles = []
                for item in window["forecast"]:
                    host = arrays(item["solver_inputs"])
                    out = arrays(item["accepted"])
                    trace = arrays(item["accepted_event"])
                    dt = float(host["dt_mom"]) / 4
                    ratio = float(host["dt_tracer"]) / float(host["dt_mom"])
                    segment = []
                    for phase, power in enumerate(host["source_schedule"]):
                        label = f"phase{phase}_"
                        args = tuple(
                            jnp.asarray(v, dtype=jnp.float64)
                            for v in (
                                out["N"],
                                out["Q"],
                                out["M"],
                                host["bg"],
                                out["phase_fractions"][phase],
                                ratio,
                                trace[label + "energy_path"][0],
                                host["preceding_shear"],
                                host["h"],
                                power,
                                dt,
                                host["ck"],
                                host["ce"],
                                host["mxl_min"],
                                host["mu_floor"],
                                host["mu_max"],
                            )
                        )
                        left, right = within_phase(args)
                        check(
                            int(left[0]) == int(right[0]) == 0
                            and same(right[2], trace[label + "end"])
                            and same((left[1] + right[1]) / 2, trace[label + "mean_mu"]),
                            "unchanged native admitted moment and endpoint",
                        )
                        segment.extend((np.asarray(left[1]), np.asarray(right[1])))
                        report["phases"] += 1
                    profiles.append(segment)
                # Every opening velocity comes from that actual carried state.
                # The entire work schedule is reconstructed before comparing its bytes.
                flow = faces
                fresh = []
                for coeff in zip(*profiles):
                    work = _face_work(columns, flow, coeff, dt / 2, rho)
                    flow = [replace(f, velocity=u) for f, u in zip(flow, work["velocity"])]
                    fresh.append(work)
                    report["momentum_stages"] += 1
                known = arrays(window["mechanical"])
                directions = []
                for i, side in enumerate(("west", "east")):
                    states = np.stack([v["rates"][i] for v in fresh]).astype(L)
                    actual = known[side].astype(L)
                    weight = L(rho) * L(columns[i].area) * columns[i].width.astype(L) * L(dt) / 2
                    gap = (states - actual) @ weight
                    got = sum(L(v["assigned"][i]) for v in fresh)
                    check(
                        same(states, actual)
                        and np.max(abs(gap)) <= limit
                        and abs(sum(gap)) <= limit
                        and abs(got - L(known["assigned"][i])) <= limit,
                        "original layer-wise and integrated work precision after native substitution",
                    )
                    directions.append(
                        dict(maximum_phase_error_J=float(np.max(abs(gap))), total_work_error_J=float(abs(sum(gap))))
                    )
                expected = arrays(window["velocity"])
                finals = tuple(expected[f"{a}-{x}-{y}"] for a, x, y in order)
                error = max(float(np.max(abs(u - f.velocity))) for u, f in zip(finals, flow))
                check(error <= 1e-13, "native momentum endpoints match the prospective reference")
                faces = [replace(f, velocity=u) for f, u in zip(faces, finals)]
                steps.append(dict(per_column=directions, maximum_velocity_error=error))
                report["windows"] += 1
                save()
    check(
        report["physical_roots"] == 0
        and report["momentum_stages"] == 96
        and report["phases"] == 96
        and report["windows"] == 12,
        "bounded native replacement on all saved controls and clocks",
    )
    report.update(
        status="verified",
        stage="complete",
        native_work_replacement_verified=True,
        scope="Native half-window viscosity reproduces the independently calculated work schedule when reused on every saved positive and baseline forecast. Each interval starts with its original carried values. This does not certify the trajectory derivative or remove its full-root dependence.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "beta", "physical_roots", "momentum_stages", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
