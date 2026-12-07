"""Predict finite mixing changes under the preceding-shear treatment."""
import os

os.environ["JAX_PLATFORMS"] = "cpu"
from pathlib import Path
import json, hashlib, time as clock, traceback, sys, ast
import numpy as np

B = Path(__file__).resolve().parent
SP = B / "eos5-unclamped-preceding-prediction-v1-specification.json"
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

OUT = B / "eos5-unclamped-preceding-prediction-v1-cpu"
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


from eos5_candidate_coupled_variation_reference_v1 import prepare_reference
from eos5_preceding_shear_variation_v1 import event_reference
from eos5_column_reference_v2 import exact

try:
    checked(SPEC["producer"])
    for dep in SPEC["sources"]:
        checked(dep)
    temporal = load(SPEC["preceding_shear_time"])
    check(temporal["preceding_shear_matched_time_passed"], "preceding-shear matched time prerequisite")
    coarse = load(SPEC["physical_root"])
    known = arrays(coarse["accepted"])
    host = arrays(coarse["inputs"])
    host.update(mu=known["input_mu"], kh=known["input_kh"])
    lagged_shear = arrays(coarse["lagged_shear"])["lagged_shear"]
    before0 = arrays(coarse["common_initial"])
    first = load(SPEC["first_step"])
    weights = arrays(first["weights"])["weights"]
    selection = load(SPEC["selection"])
    profile = arrays(selection["selected"]["profiles"])
    historical = load(SPEC["historical_parent"])
    settings = dict(historical["response_settings"], dt_mom=900.0, dt_tracer=43200.0)
    text = checked(SPEC["EOS_source"]).read_text()
    G = functions(text, types.SimpleNamespace(asarray=lambda x: x, sqrt=mp.sqrt, log=mp.log, maximum=max))
    F = functions(text, np)
    for key in list(F):
        if key == "rho0" or (key.startswith("v") and key[1:].isdigit()):
            F[key] = L(F[key])
    args = tuple(jnp.asarray(host[k]) for k in host)
    n = len(host["h"])
    dt, tr = L(900), L(43200)
    size = 2 * n - 1
    q0 = jnp.zeros(size, dtype=jnp.float64)
    beta0 = jnp.asarray(0.0, dtype=jnp.float64)
    use_preceding_shear = True
    report["inputs"] = snapshot("accepted-physical-root-inputs", host)
    report["lagged_shear"] = coarse["lagged_shear"]

    def selected_reference(v, energy0, data, s, bg, duration):
        if use_preceding_shear:
            return preceding_reference(v, energy0, dict(data, lagged_shear=lagged_shear), s, bg, duration)
        return current_reference(v, energy0, data, s, bg, duration)

    audit_candidate = types.FunctionType(
        audit_column.__code__, dict(audit_column.__globals__, reference_mapping=selected_reference)
    )

    def evaluate(q, beta):
        values = list(args)
        values[2] = args[2] * jnp.exp(q[:n])
        values[3] = jnp.concatenate((args[3][:-1] * jnp.exp(q[n:]), jnp.zeros(1, dtype=q.dtype)))
        values[9] = args[9] * jnp.exp(beta)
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

    report["stage"] = "implicit-derivative"
    save()

    def product(q, beta, dq, dbeta):
        return jax.jvp(evaluate, (q, beta), (dq, dbeta), has_aux=True)

    compiled_product = jax.jit(product).lower(q0, beta0, q0, beta0).compile()
    columns = []
    base = None
    for column in range(size + 1):
        dq = jnp.asarray(np.eye(size)[column]) if column < size else q0
        dbeta = beta0 if column < size else jnp.asarray(1.0, dtype=jnp.float64)
        state, tangent, trace = map(host_tree, compiled_product(q0, beta0, dq, dbeta))
        report["native_JVP_products"] += 1
        if base is None:
            base = state
            report["base"] = snapshot("base", base)
            report["trace"] = snapshot("base-events", trace)
            check(int(trace["status"]) == 0 and np.max(np.abs(base["residual"])) <= 1e-13, "verified derivative base")
            check(
                all(
                    np.array_equal(base[k], known[k])
                    for k in ("N", "M", "Q", "cn_high", "cn_low", "cn_delta", "input_mu", "input_kh")
                ),
                "identical finite-step preparation at derivative base",
            )
            check(
                abs(L(base["work"]) - L(known["work"]) + L(coarse["physical"]["independent_observer_work_error_J"]))
                <= L(".01"),
                "original independent baseline work precision",
            )
        else:
            check(all(np.array_equal(base[k], value) for k, value in state.items()), "same derivative base")
        columns.append(tangent)
    partial = columns.pop()
    jacobian = {k: np.stack([x[k] for x in columns], axis=-1) for k in base}
    J = jacobian["residual"]
    qbeta = np.linalg.solve(J, -partial["residual"])
    prediction = {k: partial[k] + np.tensordot(jacobian[k], qbeta, axes=([-1], [0])) for k in base}
    condition = np.linalg.cond(J, np.inf)
    eps = np.finfo(float).eps
    correction = abs(np.dot(jacobian["work"].astype(L), np.linalg.solve(J, -base["residual"]).astype(L)))
    check(
        condition * (size * eps / (1 - size * eps)) < 0.002
        and correction <= L(".01")
        and np.max(np.abs(prediction["residual"])) <= 1e-13,
        "original implicit derivative accuracy",
    )
    report.update(
        implicit_derivative=snapshot("implicit-derivative", prediction),
        linear_system=snapshot("linear-system", dict(J=J, qbeta=qbeta)),
        condition_inf=float(condition),
        inverse_residual_work_estimate_J=float(correction),
    )
    endpoints = arrays(coarse["physical"]["CN_reference"])
    reference_base, variation, diagnostics = prepare_reference(host, qbeta, endpoints, G)
    reference_base["lagged_shear"] = [exact(x) for x in lagged_shear]
    variation["energy"] = [exact(x) for x in host["energy"]]
    primal, tangent, event_stats = event_reference(reference_base, variation, trace)
    report["independent_variation"] = dict(**diagnostics, **event_stats)
    report["independent_moment_tangents"] = snapshot(
        "80-digit-tangents", {k: np.asarray([str(x) for x in values]) for k, values in tangent.items()}
    )
    for key in ("end", "mean", "mean_mu", "mean_kh", "heat"):
        check(
            all(
                abs(exact(x) - y) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(y)
                for x, y in zip(prediction[key], tangent[key])
            ),
            "independent coupled derivative " + key,
        )
    work_ref = sum(
        exact(weights[j]) * (variation["N"][j] * primal["mean_kh"][j] + reference_base["N"][j] * tangent["mean_kh"][j])
        for j in range(n)
    )
    residual_ref = [tangent["mean_mu"][j] / primal["mean_mu"][j] - exact(qbeta[j]) for j in range(n)] + [
        tangent["mean_kh"][j] / primal["mean_kh"][j] - exact(qbeta[n + j]) for j in range(n - 1)
    ]
    report["independent_work_derivative_error_J"] = float(exact(prediction["work"]) - work_ref)
    check(
        abs(exact(prediction["work"]) - work_ref) <= mp.mpf(".01")
        and max(map(abs, residual_ref)) <= mp.mpf("1e-13")
        and event_stats["maximum_event_continuity_gap"] <= 1e-13
        and event_stats["minimum_event_transversality"] > 0,
        "independent work, implicit residual and event checks",
    )
    flow = dt * (
        prediction["Q"].astype(L) @ base["mean"].astype(L) + base["Q"].astype(L) @ prediction["mean"].astype(L)
    )
    friction = dt * (
        prediction["M"].astype(L) * base["mean_mu"].astype(L) + base["M"].astype(L) * prediction["mean_mu"].astype(L)
    )
    mixing = tr * (
        prediction["input_kh"].astype(L) * base["N"].astype(L) + base["input_kh"].astype(L) * prediction["N"].astype(L)
    )
    heat = dt * prediction["heat"].astype(L)
    bank = prediction["end"].astype(L) - host["energy"].astype(L) - flow - friction + mixing + heat
    bank_scale = np.max(
        abs(prediction["end"].astype(L))
        + host["energy"].astype(L)
        + abs(flow)
        + abs(friction)
        + abs(mixing)
        + abs(heat)
    )
    rhoarea = L(host["rho0"]) * L(profile["area_t"])
    velocity = base["cn_high"][2:].astype(L) + base["cn_low"][2:].astype(L)
    velocity_tangent = prediction["cn_high"][2:].astype(L) + prediction["cn_low"][2:].astype(L)
    ke = rhoarea * np.sum(host["h"].astype(L) * np.sum(velocity * velocity_tangent, axis=0))
    credit = rhoarea * np.sum(host["width"].astype(L) * friction)
    check(
        np.max(abs(bank)) <= 500 * L(eps) * bank_scale and abs(ke + credit) <= L(coarse["physical"]["source_bound_J"]),
        "original differentiated energy budget",
    )
    compiled = jax.jit(evaluate).lower(q0, beta0).compile()
    report["cases"] = []
    points = {}
    unperturbed_host = host
    for beta in (0.001, -0.001, 0.0003, -0.0003):
        label = f"beta-{beta:+g}"
        report["current_beta"] = beta
        report["root_trials"] = []
        report["stage"] = "finite physical trial"
        q = beta * qbeta
        previous = None
        before = dict(before0)
        before["energy"] = np.asarray(jnp.asarray(unperturbed_host["energy"]) * jnp.exp(jnp.asarray(beta)))
        host = dict(unperturbed_host, energy=before["energy"])
        for request in range(1, 17):
            out, event = map(host_tree, compiled(jnp.asarray(q), jnp.asarray(beta, dtype=jnp.float64)))
            report["native_conditionals"] += 1
            check(np.array_equal(host["energy"], out["incoming_energy"]), "same incoming control in physical audit")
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

        report["cases"].append(
            dict(
                beta=beta,
                trials=list(report["root_trials"]),
                physical=entry,
                independent_ODEs=ODEs,
                accepted=report["accepted"],
                accepted_event=report["accepted_event"],
            )
        )
        points[beta] = out
        save()
    report["stage"] = "finite prediction assessment"
    report["centered_differences"] = []
    for radius in (0.001, 0.0003):
        for key in ("end", "mean", "mean_mu", "mean_kh", "heat", "work", "N", "cn_delta"):
            estimate = (points[radius][key].astype(L) - points[-radius][key].astype(L)) / (2 * L(radius))
            truth = prediction[key].astype(L)
            error = float(np.max(abs(estimate - truth)))
            limit = 1e-8 + 0.002 * float(np.max(abs(truth)))
            report["centered_differences"].append(dict(radius=radius, field=key, error=error, limit=limit))
            check(error <= limit, f"original centered difference {radius}/{key}")
    baseline, slope = L(base["work"]), L(prediction["work"])
    floor = 500 * L(eps) * abs(baseline)
    report["Taylor_orders"] = []
    report["finite_predictions"] = []
    for sign in (1, -1):
        remainder = [abs(L(points[sign * r]["work"]) - baseline - L(sign * r) * slope) for r in (0.001, 0.0003)]
        resolved = all(x > floor for x in remainder)
        order = float(np.log(remainder[0] / remainder[1]) / np.log(L(0.001) / L(0.0003))) if resolved else None
        report["Taylor_orders"].append(dict(sign=sign, order=order, remainders_J=list(map(float, remainder))))
        check(resolved and order >= 1.8, f"resolved original Taylor order {sign}")
        for r in (0.001, 0.0003):
            beta = sign * r
            change = L(points[beta]["work"]) - baseline
            predicted = L(beta) * slope
            error = abs(change - predicted) / abs(predicted)
            report["finite_predictions"].append(
                dict(
                    beta=beta,
                    actual_change_J=float(change),
                    predicted_change_J=float(predicted),
                    relative_error=float(error),
                )
            )
            check(error <= L(".1"), f"original useful prediction {beta}")
    check(
        report["native_JVP_products"] == 8
        and report["native_conditionals"] <= 64
        and report["physical_roots"] == 4
        and report["full_law_ODEs"] == 8
        and report["MP_event_references"] == 4
        and report["MP_event_exponentials"] <= 36
        and report["MP_CN_solves"] == 16
        and report["pressure_integrals"] == 32
        and report["MP_work_density_evaluations"] == 48,
        "bounded finite prediction",
    )
    report.update(status="verified", stage="complete", preceding_shear_finite_prediction_verified=True)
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
                "preceding_shear_finite_prediction_verified",
                "physical_roots",
                "finite_predictions",
                "error",
            )
        }
    )
)
if report["status"] != "verified":
    raise SystemExit(1)
