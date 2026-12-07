"""Verify the scheduled western roots and the combined two-column energy budget."""
import os

os.environ["JAX_PLATFORMS"] = "cpu"
from pathlib import Path
import json, hashlib, time as clock, traceback, sys, ast
import numpy as np

B = Path(__file__).resolve().parent
SP = B / "eos5-shared-face-causal-bilateral-v1-specification.json"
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
from eos5_staged_scheduled_audit_v1 import audit_column
from eos5_column_reference_v2 import functions
import types, zipfile

OUT = B / "eos5-shared-face-causal-bilateral-v1-cpu"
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
    positive = load(SPEC["east_positive"])
    negative = load(SPEC["east_negative"])
    check(
        positive["causal_work_timing_response_passed"] and negative["causal_work_timing_response_passed"],
        "retained signed eastern roots",
    )
    eastern = {**positive["cases"], **negative["cases"]}
    baseline_guess = None
    historical = load(SPEC["historical_parent"])
    settings = dict(historical["response_settings"], dt_mom=900.0, dt_tracer=43200.0)
    dt, tr = L(900), L(43200)
    text = checked(SPEC["EOS_source"]).read_text()
    G = functions(text, types.SimpleNamespace(asarray=lambda x: x, sqrt=mp.sqrt, log=mp.log, maximum=max))
    F = functions(text, np)
    for key in list(F):
        if key == "rho0" or (key.startswith("v") and key[1:].isdigit()):
            F[key] = L(F[key])
    audit_candidate = audit_column
    report["cases"] = {}
    for beta in ("0.0", "0.001", "-0.001"):
        label = f"west-{beta}"
        report["beta"] = beta
        report["root_trials"] = []
        momentum = load(SPEC["full_momentum"][beta])
        check(
            momentum["shared_face_work_verified"]
            and momentum["columns"][0]["index"] == [29, 5]
            and momentum["columns"][1]["index"] == [30, 5],
            "retained corrected work for both owners",
        )
        handoff = arrays(momentum["columns"][0]["handoff"])
        if beta in SPEC["uniform_mixing"]:
            retained = load(SPEC["uniform_mixing"][beta])
            west = next(c for c in retained["columns"] if c["index"] == [29, 5])
            host = arrays(west["host"])
            guess = arrays(west["physical"]["accepted"])
        else:
            host = {key: value.copy() for key, value in baseline_host.items()}
            guess = baseline_guess
            host["energy"] = handoff["energy"]
        check(
            np.array_equal(host["high"], handoff["high"])
            and np.array_equal(host["energy"], handoff["energy"])
            and np.array_equal(host["preceding_shear"], handoff["preceding_shear"]),
            "original archived western start and prior shear",
        )
        host.update(mu=guess["input_mu"], kh=guess["input_kh"])
        host.update(
            {
                key: handoff[key]
                for key in ("friction_rate", "outgoing_shear", "resolved_face_loss_J", "resolved_face_roundoff_J")
            }
        )
        debit = np.minimum(handoff["EKE"].astype(L), dt * handoff["raw_eke_rate"].astype(L)) * (
            1 - 8 * L(np.finfo(float).eps)
        )
        host["eke_rate"] = np.asarray(debit / dt, dtype=float)
        host["source_rate"] = host["friction_rate"] + host["eke_rate"]
        predictor = load(SPEC["causal_first_half"][beta])
        check(predictor["shared_face_work_verified"], "verified causal first-half predictor")
        first_report = arrays(predictor["columns"][0]["handoff"])
        check(
            np.array_equal(first_report["energy"], host["energy"])
            and np.array_equal(first_report["high"], host["high"])
            and float(first_report["elapsed_source"]) == 0,
            "same first-half and full western initial state",
        )
        early = first_report["friction_rate"].astype(L)
        late = 2 * host["friction_rate"].astype(L) - early
        report["beta"] = beta
        report["minimum_remaining_work_rate"] = float(np.min(late))
        check(np.all(late >= 0), "predicted first-half work leaves a nonnegative later credit")
        schedule = np.asarray(np.stack((early, late)) + host["eke_rate"].astype(L), dtype=float)
        host["source_schedule"] = schedule
        check(
            np.all(schedule >= host["eke_rate"])
            and np.all(
                abs(np.mean(schedule.astype(L), axis=0) - host["source_rate"].astype(L))
                <= 500 * L(np.finfo(float).eps) * host["source_rate"]
            ),
            "same integrated measured friction and finite eddy debit",
        )
        profile = dict(area_t=handoff["area"])
        before = dict(
            high=host["high"],
            low=host["low"],
            energy=host["energy"],
            EKE=handoff["EKE"],
            elapsed_source=np.asarray(0.0),
            elapsed_tracer=np.asarray(0.0),
        )
        rho, area = L(host["rho0"]), L(handoff["area"])
        weights = np.asarray(rho * area * host["width"].astype(L) * tr, dtype=float)
        lagged_shear = host["preceding_shear"]
        n = len(host["h"])
        report["inputs"] = snapshot("staged-source-inputs", host)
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
            "source_schedule",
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
            phase_fractions = jnp.minimum(
                1.0, jnp.min(inputs["source_schedule"][:, :-1] / (ratio * bg[:-1] * N[:-1]), axis=1)
            )
            phase_fractions = jnp.where(
                phase_fractions < 1, phase_fractions * (1 - 8 * jnp.finfo(q.dtype).eps), phase_fractions
            )
            fraction = jnp.min(phase_fractions)
            conductance = inputs["alpha_tke"] * (mu[1:] + mu[:-1]) / 2 / inputs["h"][1:]
            upper = conductance / inputs["width"][:-1]
            lower = conductance / inputs["width"][1:]
            diagonal = jnp.zeros_like(N).at[:-1].add(-upper).at[1:].add(-lower)
            Q = jnp.diag(diagonal) + jnp.diag(upper, 1) + jnp.diag(lower, -1)
            M = jnp.zeros_like(N)

            def phase(energy, rate, funding):
                return preceding_event(
                    N,
                    Q,
                    M,
                    bg,
                    funding,
                    ratio,
                    energy,
                    inputs["preceding_shear"],
                    inputs["h"],
                    rate,
                    inputs["dt_mom"] / 2,
                    inputs["ck"],
                    inputs["ce"],
                    inputs["mxl_min"],
                    inputs["mu_floor"],
                    inputs["mu_max"],
                )

            first = phase(inputs["energy"], inputs["source_schedule"][0], phase_fractions[0])
            second = phase(first["end"], inputs["source_schedule"][1], phase_fractions[1])
            means = {key: (first[key] + second[key]) / 2 for key in ("mean", "mean_mu", "mean_kh", "heat")}
            event = {
                **{f"phase0_{key}": value for key, value in first.items()},
                **{f"phase1_{key}": value for key, value in second.items()},
                "status": jnp.maximum(first["status"], second["status"]),
                "continuous_branch_certified": first["continuous_branch_certified"]
                & second["continuous_branch_certified"],
            }
            out = dict(end=second["end"], **means)
            out.update(
                N=N,
                Nold=stability["Nold"],
                Nnew=stability["Nnew"],
                M=M,
                Q=Q,
                fraction=fraction,
                phase_fractions=phase_fractions,
                source0=source,
                residual=jnp.concatenate((jnp.log(means["mean_mu"] / mu), jnp.log(means["mean_kh"][:-1] / kh[:-1]))),
                work=jnp.vdot(jnp.asarray(weights), N * means["mean_kh"]),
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

        report["stage"] = "independent-full-law-schedule"
        for method in ("DOP853", "RK45"):
            energy = host["energy"]
            for phase in range(2):
                ode_host = dict(
                    host,
                    energy=energy,
                    dt_mom=np.asarray(450.0),
                    dt_tracer=np.asarray(21600.0),
                    eke_rate=schedule[phase],
                )
                ode_out = dict(out, fraction=out["phase_fractions"][phase])
                values, stats = preceding_ode(ode_host, ode_out, method, 6000, lagged_shear=lagged_shear)
                report["full_law_ODEs"] += 1
                for key, truth in values.items():
                    observed = event[f"phase{phase}_{key}"]
                    difference = abs(observed.astype(L) - truth.astype(L))
                    bound = L("1e-16") + L("1e-11") * abs(truth.astype(L))
                    check(np.all(difference <= bound), f"unchanged independent {method} phase {phase} {key}")
                energy = values["end"]
        report["stage"] = "independent-physical-audit"
        entry = dict(accepted=report["accepted"], accepted_event=report["accepted_event"])
        report["cases"][beta] = case = dict(
            physical=entry, inputs=report["inputs"], root_trials=list(report["root_trials"])
        )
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
        if beta == "0.0":
            baseline_host = host
            baseline_guess = out
        east_case = eastern[beta]
        east = east_case["physical"]
        east_host = arrays(east_case["inputs"])
        east_handoff = arrays(momentum["columns"][1]["handoff"])
        check(
            np.array_equal(east_host["friction_rate"], east_handoff["friction_rate"])
            and np.array_equal(east_host["resolved_face_loss_J"], east_handoff["resolved_face_loss_J"]),
            "eastern result uses exactly the same corrected momentum allocation",
        )
        end_east = arrays(east["endpoint"])

        def change(old_host, old_eddy, end, area):
            weights = L(old_host["rho0"]) * L(area) * old_host["width"].astype(L)
            dE = np.sum(weights * (end["energy"].astype(L) - old_host["energy"].astype(L)))
            dD = np.sum(weights * (end["EKE"].astype(L) - old_eddy.astype(L)))
            return dE, dD

        west_tke, west_eddy = change(host, handoff["EKE"], carry, handoff["area"])
        east_tke, east_eddy = change(east_host, east_handoff["EKE"], end_east, east_handoff["area"])
        union = L(momentum["union_resolved_loss_J"])
        outside = L(momentum["outside_patch_work_J"])
        measured = L(host["resolved_face_loss_J"]) + L(east_host["resolved_face_loss_J"])
        check(
            abs(measured + outside - union) <= L(momentum["ownership_bound_J"]),
            "all shared work owned once, exterior shares measured",
        )
        energy = (
            -union
            + outside
            + west_tke
            + east_tke
            + west_eddy
            + east_eddy
            + L(entry["dissipation_J"])
            + L(east["dissipation_J"])
            - L(entry["nonlinear_pressure_conversion_J"])
            - L(east["nonlinear_pressure_conversion_J"])
            + L(entry["finite_enthalpy_change_J"])
            + L(east["finite_enthalpy_change_J"])
        )
        bound = 2 * L(SPEC["PE_recovery_bound_J"])
        case["combined_energy"] = dict(
            residual_J=float(energy),
            bound_J=float(bound),
            allocated_momentum_J=float(measured),
            exterior_share_J=float(outside),
            west_donor_change_J=float(west_eddy),
            east_donor_change_J=float(east_eddy),
            east_endpoint=east["endpoint"],
        )
        check(abs(energy) <= bound, "combined physical budget with both scheduled roots")
        check(
            np.all(carry["EKE"] >= 0)
            and np.all(end_east["EKE"] >= 0)
            and all(np.array_equal(carry[k], end_east[k]) for k in ("elapsed_source", "elapsed_tracer")),
            "matched physical end clocks and finite donors",
        )
        save()
    check(
        report["physical_roots"] == 3
        and report["root_iterates"] <= 48
        and report["native_JVP_products"] == 63
        and report["native_conditionals"] <= 108
        and report["MP_event_references"] == 6
        and report["MP_CN_solves"] == 6
        and report["pressure_integrals"] == 66
        and report["MP_work_density_evaluations"] == 120
        and report["full_law_ODEs"] == 12,
        "bounded western root budget",
    )
    report.update(
        status="verified",
        stage="complete",
        bilateral_scheduled_energy_verified=True,
        scope="Three scheduled western correction roots use the same independently verified momentum stages as the eastern receiver. The combined budgets include each exterior share once.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(
    json.dumps(
        {
            key: report.get(key)
            for key in (
                "status",
                "stage",
                "beta",
                "root_iterates",
                "scheduled_effect_J",
                "fine_effect_J",
                "response_miss_J",
                "error",
            )
        }
    )
)
if report["status"] != "verified":
    raise SystemExit(1)
