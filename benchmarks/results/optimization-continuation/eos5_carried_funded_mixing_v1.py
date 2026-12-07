"""Advance the carried coastal column and independently balance both staged intervals."""
import os

os.environ["JAX_PLATFORMS"] = "cpu"
from pathlib import Path
import json, hashlib, time as clock, traceback, sys, ast
import numpy as np

B = Path(__file__).resolve().parent
SP = B / "eos5-carried-funded-mixing-v1-specification.json"
SPEC = json.loads(SP.read_text())
sys.path.insert(0, SPEC["worktree"])
sys.path.insert(
    0, "/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps"
)
p = Path(SPEC["configuration"]["path"])
assert hashlib.sha256(p.read_bytes()).hexdigest() == SPEC["configuration"]["sha256"]
fn = next(x for x in ast.parse(p.read_text()).body if isinstance(x, ast.FunctionDef) and x.name == "configure")
exec(compile(ast.Module(body=[fn], type_ignores=[]), str(p), "exec"), globals())
configure("cpu")
import mpmath as mp

mp.mp.dps = 80
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.prepared_column_native import _increments, _stability
from benchmarks.ad_demos.prepared_column_events import integrate_floored_history as candidate_event
from eos5_candidate_history_reference_v1 import reference_mapping as current_reference
from eos5_preceding_shear_reference_v2 import reference_mapping as preceding_reference
from eos5_jax_preceding_shear_events_v2 import integrate as preceding_event
from eos5_preceding_shear_ode_v1 import integrate as preceding_ode
from eos5_candidate_history_ode_v1 import integrate as full_law_ode
from eos5_staged_column_audit_v2 import audit_column
from eos5_column_reference_v2 import functions, finite_energy, exact
import types, zipfile

OUT = B / "eos5-carried-funded-mixing-v1-cpu"
OUT.mkdir(exist_ok=False)
START = clock.perf_counter()
L = np.longdouble
report = dict(
    status="running",
    stage="admission",
    checks=[],
    root_trials=[],
    native_conditionals=0,
    native_JVP_products=0,
    root_iterates=0,
    physical_roots=0,
    MP_event_references=0,
    MP_event_exponentials=0,
    MP_CN_solves=0,
    pressure_integrals=0,
    MP_work_density_evaluations=0,
    full_law_ODEs=0,
    new_AD=0,
)


def ref(p):
    p = Path(p)
    return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def checked(v):
    assert ref(v["path"]) == v
    return Path(v["path"])


def load(v):
    return json.loads(checked(v).read_text())


def arrays(v):
    with np.load(checked(v), allow_pickle=False) as z:
        return {n: z[n] for n in z.files}


def save():
    report["seconds"] = clock.perf_counter() - START
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(v, name):
    report["checks"].append(dict(name=name, passed=bool(v)))
    save()
    assert bool(v), name


label = "common"


def snapshot(name, values):
    p = OUT / (label + "-" + name + ".npz")
    np.savez_compressed(p, **values)
    return ref(p)


def host_tree(values):
    return {k: np.asarray(v).copy() for k, v in values.items()}


try:
    checked(SPEC["producer"])
    for dep in SPEC["sources"]:
        checked(dep)
    first = load(SPEC["first_step"])
    stage = load(SPEC["measured_work"])
    check(stage["fixed_current_work_verified"], "native momentum work admission")
    handoff = arrays(stage["handoff"])
    alignment = load(SPEC["alignment"])
    point = arrays(alignment["aligned_state"])
    selection = load(SPEC["selection"])
    profile = arrays(selection["selected"]["profiles"])
    historical = load(SPEC["historical_parent"])
    settings = dict(historical["response_settings"], dt_mom=900.0, dt_tracer=43200.0)
    first_decision = load(SPEC["first_decision"])
    physical_first = first_decision["verified"]["physical"]
    first_solve = load(first_decision["results"]["eos5-staged-funded-mixing-v1"])
    host_first = arrays(first_solve["inputs"])
    old_endpoint = arrays(physical_first["accepted"])
    host = arrays(first["inputs"])
    initial = arrays(first["initial"])
    check(stage["incoming_carry"] == physical_first["endpoint"], "same carried state in both numerical stages")
    before = arrays(physical_first["endpoint"])
    host.update(high=before["high"], low=before["low"], energy=before["energy"], previous=before["previous_source"])
    dt, tr = L(host["dt_mom"]), L(host["dt_tracer"])
    check(
        dt == L(handoff["dt_mom"])
        and tr == L(handoff["dt_tracer"])
        and stage["previous_water_index"] == alignment["time_alignment"]["current_water_index"],
        "same source, water and tracer chronology",
    )
    check(
        np.all(before["energy"] > 0)
        and np.all(before["EKE"] >= 0)
        and np.array_equal(handoff["preceding_shear"], before["preceding_shear"])
        and np.array_equal(handoff["elapsed_source"], before["elapsed_source"])
        and np.array_equal(handoff["elapsed_tracer"], before["elapsed_tracer"]),
        "continuous causal shear, energy and time carry",
    )
    check(
        np.array_equal(host["width"][:-1], handoff["widths"][:-1]) and host["width"][-1] == handoff["widths"][-1] / 2,
        "matched W-cell work volumes",
    )
    lagged_shear = handoff["preceding_shear"]
    host["preceding_shear"] = lagged_shear
    host["outgoing_shear"] = handoff["outgoing_shear"]
    host["friction_rate"] = handoff["friction_rate"]
    debit = np.minimum(before["EKE"].astype(L), dt * point["eke_rate"].astype(L)) * (1 - 8 * L(np.finfo(float).eps))
    host["eke_rate"] = np.asarray(debit / dt, dtype=float)
    host["source_rate"] = host["friction_rate"] + host["eke_rate"]
    check(
        np.all(
            abs(host["source_rate"].astype(L) - host["friction_rate"].astype(L) - host["eke_rate"].astype(L))
            <= 500 * L(np.finfo(float).eps) * host["source_rate"]
        ),
        "combine exactly one physical friction and eddy source",
    )
    # Recover local allocated work from face endpoint kinetic energies, independently of stress times shear.
    with np.load(checked(SPEC["archive_state"]), allow_pickle=False) as data:
        i, j = selection["selected"]["native_index"]
        k = int(data["kbot"][i, j]) - 1
        areas = np.asarray(
            [data["area_u"][i - 1, j], data["area_u"][i, j], data["area_v"][i, j - 1], data["area_v"][i, j]], dtype=L
        )
        masks = np.stack(
            [data["maskU"][i - 1, j, k:], data["maskU"][i, j, k:], data["maskV"][i, j - 1, k:], data["maskV"][i, j, k:]]
        )
    measure = L(host["rho0"]) * areas[:, None] * host["h"].astype(L) * masks / 2
    old_u, new_u = (handoff[key].astype(L) for key in ("shear_face_velocity_old", "shear_face_velocity_new"))
    ke_loss = np.sum(measure * (old_u - new_u) * (old_u + new_u) / 2)
    ke_bound = 500 * L(np.finfo(float).eps) * np.sum(measure * (old_u**2 + new_u**2) / 2)
    credit = (
        dt * L(host["rho0"]) * L(profile["area_t"]) * np.sum(host["width"].astype(L) * host["friction_rate"].astype(L))
    )
    report.update(
        local_allocated_loss_J=float(ke_loss), measured_credit_J=float(credit), local_credit_bound_J=float(ke_bound)
    )
    check(ke_loss > 0 and abs(ke_loss - credit) <= ke_bound, "separate localized resolved work validation")
    host.update(resolved_face_loss_J=np.asarray(ke_loss), resolved_face_roundoff_J=np.asarray(ke_bound))
    host["mu"] = handoff["incoming_viscosity"]
    incoming_N = old_endpoint["Nnew"]
    raw = float(host["ck"]) * before["energy"] * np.sqrt(2 / incoming_N)
    Pr = np.clip(6.6 * incoming_N / np.maximum(lagged_shear, 1e-12), 1, 10)
    host["kh"] = np.maximum(host["bg"], raw / Pr)
    host["kh"][-1] = 0
    n = len(host["mu"])
    weights = arrays(first["weights"])["weights"]
    text = checked(SPEC["EOS_source"]).read_text()
    G = functions(text, types.SimpleNamespace(asarray=lambda x: x, sqrt=mp.sqrt, log=mp.log, maximum=max))
    F = functions(text, np)
    for key in list(F):
        if key == "rho0" or (key.startswith("v") and key[1:].isdigit()):
            F[key] = L(F[key])
    label = "carried-funded"
    report["inputs"] = snapshot("physical-inputs", host)
    report["source_stage"] = SPEC["measured_work"]
    audit_candidate = types.FunctionType(
        audit_column.__code__, dict(audit_column.__globals__, reference_mapping=preceding_reference)
    )
    used = (
        "high",
        "low",
        "mu",
        "kh",
        "h",
        "d",
        "pressure",
        "width",
        "bg",
        "energy",
        "preceding_shear",
        "source_rate",
        "dt_mom",
        "dt_tracer",
        "gravity",
        "rho0",
        "ck",
        "ce",
        "mxl_min",
        "mu_floor",
        "mu_max",
        "alpha_tke",
    )
    inputs = {key: jnp.asarray(host[key]) for key in used}

    def evaluate(q):
        mu = inputs["mu"] * jnp.exp(q[:n])
        kh = jnp.concatenate((inputs["kh"][:-1] * jnp.exp(q[n:]), jnp.zeros(1, dtype=q.dtype)))
        cn = _increments(
            inputs["high"],
            inputs["low"],
            jnp.stack((kh, kh)),
            inputs["h"],
            inputs["d"],
            jnp.repeat(inputs["dt_tracer"], 2),
        )
        stability = _stability(
            inputs["high"],
            inputs["low"],
            cn["high"],
            cn["low"],
            inputs["pressure"],
            inputs["d"],
            inputs["gravity"],
            inputs["rho0"],
        )
        N = stability["Nmid"]
        ratio = inputs["dt_tracer"] / inputs["dt_mom"]
        source = inputs["source_rate"]
        bg = inputs["bg"]
        fraction = jnp.minimum(1.0, jnp.min(source[:-1] / (ratio * bg[:-1] * N[:-1])))
        fraction = jnp.where(fraction < 1, fraction * (1 - 8 * jnp.finfo(q.dtype).eps), fraction)
        conductance = inputs["alpha_tke"] * (mu[1:] + mu[:-1]) / 2 / inputs["h"][1:]
        upper = conductance / inputs["width"][:-1]
        lower = conductance / inputs["width"][1:]
        diagonal = jnp.zeros_like(N).at[:-1].add(-upper).at[1:].add(-lower)
        Q = jnp.diag(diagonal) + jnp.diag(upper, 1) + jnp.diag(lower, -1)
        M = jnp.zeros_like(N)
        event = preceding_event(
            N,
            Q,
            M,
            bg,
            fraction,
            ratio,
            inputs["energy"],
            inputs["preceding_shear"],
            inputs["h"],
            source,
            inputs["dt_mom"],
            inputs["ck"],
            inputs["ce"],
            inputs["mxl_min"],
            inputs["mu_floor"],
            inputs["mu_max"],
        )
        out = {key: event[key] for key in ("end", "mean", "mean_mu", "mean_kh", "heat")}
        out.update(
            N=N,
            Nold=stability["Nold"],
            Nnew=stability["Nnew"],
            M=M,
            Q=Q,
            fraction=fraction,
            source0=source,
            residual=jnp.concatenate((jnp.log(event["mean_mu"] / mu), jnp.log(event["mean_kh"][:-1] / kh[:-1]))),
            work=jnp.vdot(jnp.asarray(weights), N * event["mean_kh"]),
            cn_delta=cn["delta"],
            cn_high=cn["high"],
            cn_low=cn["low"],
            input_mu=mu,
            input_kh=kh,
            incoming_energy=inputs["energy"],
        )
        return out, event

    report["stage"] = "initial-mean-Jacobian-preconditioner"
    save()
    size = 2 * n - 1
    q = np.zeros(size)
    q0 = jnp.zeros(size, dtype=jnp.float64)

    def product(x, seed):
        return jax.jvp(evaluate, (x,), (seed,), has_aux=True)

    product_map = jax.jit(product).lower(q0, q0).compile()
    columns = []
    initial_out = None
    for j in range(size):
        out, tangent, event = product_map(q0, jnp.asarray(np.eye(size)[j]))
        jax.block_until_ready((out, tangent, event))
        out, tangent, event = host_tree(out), host_tree(tangent), host_tree(event)
        report["native_JVP_products"] += 1
        report["native_conditionals"] += 1
        if initial_out is None:
            initial_out, initial_event = out, event
            report["initial_conditional"] = snapshot("initial-conditional", out)
            report["initial_event"] = snapshot("initial-event", event)
        else:
            check(
                all(np.array_equal(out[k], initial_out[k]) for k in out),
                "sameinitialphysicalpointacrosspreconditionerproducts " + str(j),
            )
        check(
            int(event["status"]) == 0 and bool(event["continuous_branch_certified"]) and np.all(out["end"] > 0),
            "nativeinitialeventadmission " + str(j),
        )
        columns.append(tangent["residual"])
    J = np.stack(columns, axis=-1)
    report["initial_Jacobian"] = snapshot("initial-Jacobian", dict(J=J))
    report["initial_condition_inf"] = float(np.linalg.cond(J, np.inf))
    save()
    compiled = jax.jit(evaluate).lower(q0).compile()
    previous = None
    report["stage"] = "unclipped-physical-root"
    save()
    for request in range(1, 17):
        if request == 1:
            out, event = initial_out, initial_event
        else:
            out, event = compiled(jnp.asarray(q))
            jax.block_until_ready((out, event))
            out, event = host_tree(out), host_tree(event)
            report["native_conditionals"] += 1
        report["root_iterates"] += 1
        err = float(np.max(abs(out["residual"])))
        cnwork = np.sum(weights.astype(L) * out["N"].astype(L) * out["input_kh"].astype(L))
        gap = abs(L(out["work"]) - cnwork)
        flow = dt * (out["Q"].astype(L) @ out["mean"].astype(L))
        source = dt * host["friction_rate"].astype(L)
        bank = (
            out["end"].astype(L)
            - host["energy"].astype(L)
            - flow
            - source
            - dt * host["eke_rate"].astype(L)
            + tr * out["input_kh"].astype(L) * out["N"].astype(L)
            + dt * out["heat"].astype(L)
        )
        bound = (
            500
            * L(np.finfo(float).eps)
            * np.max(host["energy"].astype(L) + source + dt * host["eke_rate"].astype(L) + np.maximum(flow, 0))
        )
        point_ref = snapshot("request-" + str(request), dict(q=q, **out))
        event_ref = snapshot("event-" + str(request), event)
        report["root_trials"].append(
            dict(
                request=request,
                root_residual=err,
                work_consistency_gap_J=float(gap),
                bank_error=float(np.max(abs(bank))),
                bank_bound=float(bound),
                point=point_ref,
                event=event_ref,
            )
        )
        save()
        check(
            int(event["status"]) == 0 and bool(event["continuous_branch_certified"]) and np.all(out["end"] > 0),
            "nativephysicaleventadmission " + str(request),
        )
        eligible = err <= 1e-13 and gap <= L(".01") and np.max(abs(bank)) <= bound
        if eligible and previous is not None and abs(L(out["work"]) - previous) <= L(".01"):
            report.update(
                accepted=point_ref,
                accepted_event=event_ref,
                root_residual=err,
                tighter_work_change_J=float(abs(L(out["work"]) - previous)),
            )
            report["physical_roots"] += 1
            break
        previous = L(out["work"]) if eligible else None
        q = q - np.linalg.solve(J, out["residual"])
    else:
        raise AssertionError("Original16rootiteratecap")
    report["stage"] = "independent-full-law-trajectories"
    save()
    ODEs = []
    for method in ("DOP853", "RK45"):
        ode_host = dict(host, eke_rate=host["source_rate"])
        values, stats = preceding_ode(
            ode_host, out, method, SPEC["budget"]["maximum_rhs_per_ODE"], lagged_shear=lagged_shear
        )
        report["full_law_ODEs"] += 1
        comparisons = []
        for key, true in values.items():
            difference = abs(out[key].astype(L) - true.astype(L))
            tolerance = L("1e-16") + L("1e-11") * abs(true.astype(L))
            comparisons.append(
                dict(
                    moment=key,
                    passed=bool(np.all(difference <= tolerance)),
                    maximum_error=float(np.max(difference)),
                )
            )
            check(comparisons[-1]["passed"], "independentfull-law " + method + "/" + key)
        ODEs.append(dict(**stats, comparisons=comparisons, fields=snapshot("full-law-" + method, values)))
        report["independent_ODEs"] = ODEs
        save()
    report["stage"] = "independent-physical-audit"
    save()
    entry = dict(accepted=report["accepted"], accepted_event=report["accepted_event"])
    report["physical"] = entry
    carry = audit_candidate(
        entry,
        out,
        event,
        host,
        before,
        settings,
        profile,
        G,
        F,
        report,
        check,
        save,
        snapshot,
        arrays,
        SPEC["PE_recovery_bound_J"],
        label,
    )

    check(
        report["root_iterates"] <= 16
        and report["native_JVP_products"] == 7
        and report["native_conditionals"] <= 22
        and report["physical_roots"] == 1
        and report["MP_event_references"] == 1
        and report["full_law_ODEs"] == 2
        and report["MP_CN_solves"] == 2
        and report["pressure_integrals"] == 8
        and report["MP_work_density_evaluations"] == 12,
        "original bounded staged physical solve",
    )
    report["stage"] = "cumulative-energy-audit"
    bank_weights = L(host["rho0"]) * L(profile["area_t"]) * host["width"].astype(L)
    check(
        float(carry["elapsed_source"]) == 2 * float(dt) and float(carry["elapsed_tracer"]) == 2 * float(tr),
        "two intervals on the original clocks",
    )
    total_donor = dt * (host_first["eke_rate"].astype(L) + host["eke_rate"].astype(L))
    consumed = initial["EKE"].astype(L) - carry["EKE"].astype(L)
    check(
        np.all(carry["EKE"] >= 0)
        and np.all(
            abs(consumed - total_donor) <= 500 * L(np.finfo(float).eps) * np.maximum(initial["EKE"], total_donor)
        ),
        "cumulative finite donor",
    )
    initial_ts = [
        [exact(x) + exact(y) for x, y in zip(hi, lo)] for hi, lo in zip(initial["high"][:2], initial["low"][:2])
    ]
    final_ts = [[exact(x) + exact(y) for x, y in zip(hi, lo)] for hi, lo in zip(carry["high"], carry["low"])]
    for a0, a1, name in zip(initial_ts, final_ts, ("temperature", "salinity")):
        weights_mp = list(map(exact, host["h"]))
        change = sum(w * (x - y) for w, x, y in zip(weights_mp, a1, a0))
        scale = max(mp.mpf(1), abs(sum(w * x for w, x in zip(weights_mp, a0))))
        check(abs(change) <= mp.mpf("1e-12") * scale, "two-step " + name + " inventory")
    actual_energy = finite_energy(
        *initial_ts, *final_ts, host["pressure"], host["h"], host["rho0"], profile["area_t"], G
    )
    report["pressure_integrals"] += n
    resolved_loss = L(host_first["resolved_face_loss_J"]) + L(host["resolved_face_loss_J"])
    turbulent_change = np.sum(bank_weights * (carry["energy"].astype(L) - initial["energy"].astype(L)))
    eddy_change = -np.sum(bank_weights * consumed)
    heat = L(physical_first["dissipation_J"]) + L(entry["dissipation_J"])
    conversion = L(physical_first["nonlinear_pressure_conversion_J"]) + L(entry["nonlinear_pressure_conversion_J"])
    residual = exact(-resolved_loss + turbulent_change + eddy_change + heat - conversion) + actual_energy
    bound = 2 * L(SPEC["PE_recovery_bound_J"])
    report["cumulative_energy"] = dict(
        residual_J=float(residual),
        bound_J=float(bound),
        momentum_loss_J=float(resolved_loss),
        turbulent_change_J=float(turbulent_change),
        eddy_debit_J=float(-eddy_change),
        dissipation_J=float(heat),
        enthalpy_change_J=float(actual_energy),
        nonlinear_conversion_J=float(conversion),
    )
    check(
        abs(residual) <= exact(bound) and report["pressure_integrals"] == 12,
        "independent cumulative two-step energy closure",
    )
    report.update(
        status="verified",
        stage="complete",
        two_interval_staged_mixing_verified=True,
        scope="Two independently checked vertical intervals with carried local tracer, turbulent and eddy energy, staggered velocity and shear. Neighboring tracer cells provide prescribed boundary data.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(
    json.dumps(
        {
            k: report.get(k)
            for k in (
                "status",
                "stage",
                "two_interval_staged_mixing_verified",
                "root_iterates",
                "local_allocated_loss_J",
                "physical_roots",
                "error",
            )
        }
    )
)
if report["status"] != "verified":
    raise SystemExit(1)
