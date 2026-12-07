"""Check the incoming-energy response at a matched horizon."""
import os

os.environ["JAX_PLATFORMS"] = "cpu"
from pathlib import Path
import json, hashlib, time as clock, traceback, sys, ast
import numpy as np

B = Path(__file__).resolve().parent
SP = B / "eos5-unclamped-preceding-response-time-v1-specification.json"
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
from benchmarks.ad_demos.prepared_column_native import prepare
from benchmarks.ad_demos.prepared_column_events import integrate_floored_history as candidate_event
from eos5_candidate_history_reference_v1 import reference_mapping as current_reference
from eos5_preceding_shear_reference_v2 import reference_mapping as preceding_reference
from eos5_jax_preceding_shear_events_v2 import integrate as preceding_event
from eos5_preceding_shear_ode_v1 import integrate as preceding_ode
from eos5_candidate_history_ode_v1 import integrate as full_law_ode
from eos5_physical_column_audit_v2 import audit_column
from eos5_column_reference_v2 import functions
import types, zipfile

OUT = B / "eos5-unclamped-preceding-response-time-v1-cpu"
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
    for source in SPEC["sources"]:
        checked(source)
    comparison = load(SPEC["comparison"])
    first = load(SPEC["first_step"])
    alignment = load(SPEC["alignment"])
    selection = load(SPEC["selection"])
    historical = load(SPEC["historical_parent"])
    settings = dict(historical["response_settings"], dt_mom=450.0, dt_tracer=21600.0)
    point = arrays(alignment["aligned_state"])
    profile = arrays(selection["selected"]["profiles"])
    check(first["unclipped_first_physical_step_verified"], "verified common incoming state")
    initial = arrays(first["causal_history"])
    initial_shear = arrays(first["accepted"])["M"]
    host0 = arrays(first["inputs"])
    host0.update(dt_mom=np.asarray(450.0), dt_tracer=np.asarray(21600.0))
    n = len(host0["h"])
    dt, tr = L(450), L(21600)
    weights = arrays(first["weights"])["weights"] / 2
    text = checked(SPEC["EOS_source"]).read_text()
    G = functions(text, types.SimpleNamespace(asarray=lambda x: x, sqrt=mp.sqrt, log=mp.log, maximum=max))
    F = functions(text, np)
    for key in list(F):
        if key == "rho0" or (key.startswith("v") and key[1:].isdigit()):
            F[key] = L(F[key])
    report["common_initial"] = first["causal_history"]
    finite = load(SPEC["finite_prediction"])
    temporal = load(SPEC["baseline_time"])
    check(finite["preceding_shear_finite_prediction_verified"] and temporal["preceding_shear_matched_time_passed"],
          "verified finite predictions and matched-time baseline")
    base = temporal["models"]["preceding_shear"]
    base_fine_work = sum(L(step["physical"]["mixing_work_J"]) for step in base["half_steps"])
    base_coarse_work = L(base["coarse_work_J"])
    report["baseline_fine_work_J"] = float(base_fine_work)
    report["baseline_coarse_work_J"] = float(base_coarse_work)
    report["cases"] = {}
    model = "preceding_shear"
    use_preceding_shear = True
    for beta in (.001, -.001):
        reference_model = next(case for case in finite["cases"] if case["beta"] == beta)
        before = dict(initial, energy=arrays(reference_model["accepted"])["incoming_energy"])
        lagged_shear = initial_shear
        means = arrays(base["half_steps"][0]["accepted"])
        model_report = dict(half_steps=[], coarse_work_J=reference_model["physical"]["mixing_work_J"])
        report["cases"][str(beta)] = model_report
        for half in (1, 2):
            label = f"beta-{beta:+g}-half-{half}"
            report["current_beta"] = beta
            report["current_model"] = model
            report["current_half"] = half
            report["root_trials"] = []
            host = dict(
                host0,
                high=before["high"],
                low=before["low"],
                energy=before["energy"],
                previous=before["previous_source"],
                mu=means["input_mu"],
                kh=means["input_kh"],
            )
            debit = np.minimum(before["EKE"].astype(L), dt * point["eke_rate"].astype(L)) * (
                1 - 8 * L(np.finfo(float).eps)
            )
            host["eke_rate"] = np.asarray(debit / dt, dtype=float)
            args = tuple(jnp.asarray(host[k]) for k in host)
            report["inputs"] = snapshot("physical-inputs", host)
            shear_ref = snapshot("incoming-history-shear", dict(lagged_shear=lagged_shear))

            def selected_reference(v, energy0, data, s, bg, duration):
                if use_preceding_shear:
                    return preceding_reference(v, energy0, dict(data, lagged_shear=lagged_shear), s, bg, duration)
                return current_reference(v, energy0, data, s, bg, duration)

            audit_candidate = types.FunctionType(
                audit_column.__code__, dict(audit_column.__globals__, reference_mapping=selected_reference)
            )

            def evaluate(q):
                values = list(args)
                values[2] = args[2] * jnp.exp(q[:n])
                values[3] = jnp.concatenate((args[3][:-1] * jnp.exp(q[n:]), jnp.zeros(1, dtype=q.dtype)))
                cn, z, event_args = prepare(*values)
                event_args = list(event_args)
                event_args[7] = jnp.asarray(lagged_shear) if use_preceding_shear else event_args[7]
                event = (preceding_event if use_preceding_shear else candidate_event)(*event_args)
                out = {key: event[key] for key in ("end", "mean", "mean_mu", "mean_kh", "heat")}
                out.update({key: z[key] for key in ("N", "Nold", "Nnew", "M", "Q", "fraction", "source0")})
                out.update(
                    residual=jnp.concatenate(
                        (jnp.log(event["mean_mu"] / values[2]), jnp.log(event["mean_kh"][:-1] / values[3][:-1]))
                    ),
                    work=jnp.vdot(jnp.asarray(weights), z["N"] * event["mean_kh"]),
                    cn_delta=cn["delta"],
                    cn_high=cn["high"],
                    cn_low=cn["low"],
                    input_mu=values[2],
                    input_kh=values[3],
                    incoming_energy=values[9],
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
                source = dt * out["M"].astype(L) * out["mean_mu"].astype(L)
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
                values, stats = (
                    preceding_ode(host, out, method, SPEC["budget"]["maximum_rhs_per_ODE"], lagged_shear=lagged_shear)
                    if use_preceding_shear
                    else full_law_ode(host, out, method, SPEC["budget"]["maximum_rhs_per_ODE"])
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

            model_report["half_steps"].append(
                dict(
                    accepted=report["accepted"],
                    accepted_event=report["accepted_event"],
                    root_residual=report["root_residual"],
                    root_iterates=len(report["root_trials"]),
                    root_trials=list(report["root_trials"]),
                    physical=entry,
                    independent_ODEs=ODEs,
                    inputs=report["inputs"],
                    lagged_shear=shear_ref,
                )
            )
            before, lagged_shear, means = carry, out["M"], out
            save()
        coarse_endpoint = arrays(reference_model["physical"]["endpoint"])
        check(
            all(np.array_equal(before[k], coarse_endpoint[k]) for k in ("elapsed_source", "elapsed_tracer")),
            "matched endpoint clocks " + model,
        )
        coarse_donor = initial["EKE"].astype(L) - coarse_endpoint["EKE"].astype(L)
        donor_gap = np.max(np.abs(before["EKE"].astype(L) - coarse_endpoint["EKE"].astype(L)))
        check(
            donor_gap <= 500 * L(np.finfo(float).eps) * np.max(coarse_donor),
            "same finite EKE withdrawal over the matched horizon " + model,
        )
        keys = ("mixing_work_J", "dissipation_J", "friction_credit_J", "finite_enthalpy_change_J",
                "nonlinear_pressure_conversion_J", "physical_TKE_final_J")
        totals = {key: L(model_report["half_steps"][-1]["physical"][key]) if key == "physical_TKE_final_J"
                  else sum(L(step["physical"][key]) for step in model_report["half_steps"]) for key in keys}
        allocation_shifts = {key: totals[key] - L(reference_model["physical"][key]) for key in keys}
        allocation_allowance = 3 * L(SPEC["PE_recovery_bound_J"])
        allocation_pass = all(abs(x) + allocation_allowance <= L(SPEC["allocation_budget_J"])
                              for x in allocation_shifts.values())
        fine_effect = totals["mixing_work_J"] - base_fine_work
        coarse_effect = L(model_report["coarse_work_J"]) - base_coarse_work
        response_shift = fine_effect - coarse_effect
        response_allowance = 6 * L(SPEC["PE_recovery_bound_J"])
        response_pass = abs(response_shift) + response_allowance <= L(SPEC["response_budget_J"])
        model_report.update(coarse_effect_J=float(coarse_effect), fine_effect_J=float(fine_effect),
                            response_shift_J=float(response_shift),
                            response_relative_shift=float(response_shift / coarse_effect),
                            response_allowance_J=float(response_allowance),
                            response_budget_J=SPEC["response_budget_J"], response_pass=bool(response_pass),
                            allocation_shifts_J={key:float(value) for key,value in allocation_shifts.items()},
                            allocation_allowance_J=float(allocation_allowance),
                            allocation_budget_J=SPEC["allocation_budget_J"], allocation_pass=bool(allocation_pass))
        report["stage"] = "matched-time response assessment"
        check(allocation_pass, f"matched energy allocation {beta}")
        check(response_pass, f"matched mixing-work response {beta}")
    check(
        report["root_iterates"] <= 64
        and report["native_JVP_products"] == 28
        and report["native_conditionals"] <= 88
        and report["physical_roots"] == 4
        and report["full_law_ODEs"] == 8
        and report["MP_event_references"] == 4
        and report["MP_event_exponentials"] <= 36
        and report["MP_CN_solves"] == 16
        and report["pressure_integrals"] == 32
        and report["MP_work_density_evaluations"] == 48,
        "bounded matched-time experiment",
    )
    report.update(
        status="verified",
        stage="complete",
        preceding_shear_response_time_passed=True,
        scope="Prescribed four-level column. Matched horizon and finite donor, with each treatment carrying its own friction history.",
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
                "current_model",
                "current_half",
                "preceding_shear_response_time_passed",
                "root_iterates",
                "physical_roots",
                "seconds",
                "error",
            )
        }
    )
)
if report["status"] != "verified":
    raise SystemExit(1)
