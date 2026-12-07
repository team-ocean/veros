"""Verify the second interval with both tracer columns affecting the shared face."""
import os

os.environ["JAX_PLATFORMS"] = "cpu"
from pathlib import Path
import json, hashlib, time as clock, traceback, sys, ast
import numpy as np

B = Path(__file__).resolve().parent
SP = B / "eos5-shared-face-mixing-v2-specification.json"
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

OUT = B / "eos5-shared-face-mixing-v2-cpu"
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
    stage = load(SPEC["measured_work"])
    check(
        stage["shared_face_work_verified"] and stage["native_friction_stage_calls"] == 1,
        "independently allocated shared momentum work",
    )
    historical = load(SPEC["historical_parent"])
    settings = dict(historical["response_settings"], dt_mom=900.0, dt_tracer=43200.0)
    dt, tr = L(settings["dt_mom"]), L(settings["dt_tracer"])
    text = checked(SPEC["EOS_source"]).read_text()
    check(
        hashlib.sha256(text.encode()).hexdigest()
        == historical["provenance"]["source_sha256"]["veros/core/density/gsw.py"],
        "unchanged independent EOS5",
    )
    G = functions(text, types.SimpleNamespace(asarray=lambda x: x, sqrt=mp.sqrt, log=mp.log, maximum=max))
    F = functions(text, np)
    for key in list(F):
        if key == "rho0" or (key.startswith("v") and key[1:].isdigit()):
            F[key] = L(F[key])
    audit_candidate = types.FunctionType(
        audit_column.__code__, dict(audit_column.__globals__, reference_mapping=preceding_reference)
    )
    report["source_stage"] = SPEC["measured_work"]
    report["columns"] = []
    contributions = []
    cumulative = []
    first = load(SPEC["first_root"])
    first_work = load(SPEC["first_stage"])
    check(
        first["shared_face_mixing_verified"] and first_work["shared_face_work_verified"],
        "verified first interval, including momentum ownership",
    )
    check(
        stage["incoming_carries"]
        == [dict(index=c["index"], endpoint=c["physical"]["endpoint"]) for c in first["columns"]],
        "unchanged pair carry used by momentum",
    )
    for column, prior, origin in zip(stage["columns"], first["columns"], first_work["columns"]):
        check(column["index"] == prior["index"] == origin["index"], "same live paired columns")
        label = "column-" + ("-".join(map(str, column["index"])))
        report["current_column"] = column["index"]
        report["root_trials"] = []
        handoff = arrays(column["handoff"])
        lagged_shear = handoff["preceding_shear"]
        h, d, width = (handoff[key] for key in ("h", "d", "width"))
        bg = np.maximum(
            settings["kappaH_min"], (0.8 + 1.05 / settings["pi"] * np.arctan((-handoff["zw"] - 2500.0) / 222.2)) * 1e-4
        )
        bg[-1] = 0
        energy = handoff["energy"]
        N = handoff["N"]
        rho, area = L(settings["rho_0"]), L(handoff["area"])
        profile = dict(area_t=handoff["area"])
        weights = np.asarray(rho * area * width.astype(L) * tr, dtype=float)
        n = len(energy)
        raw = settings["c_k"] * energy * np.sqrt(2 / N)
        Pr = np.clip(6.6 * N / np.maximum(lagged_shear, 1e-12), 1, 10)
        mu = handoff["incoming_viscosity"]
        kh = np.maximum(bg, raw / Pr)
        kh[-1] = 0
        high = handoff["high"]
        before = dict(
            high=high,
            low=handoff["low"],
            energy=energy,
            EKE=handoff["EKE"],
            elapsed_source=handoff["elapsed_source"],
            elapsed_tracer=handoff["elapsed_tracer"],
        )
        exact_first_endpoint = arrays(prior["physical"]["endpoint"])
        check(
            all(np.array_equal(value, exact_first_endpoint[key]) for key, value in before.items())
            and np.array_equal(lagged_shear, exact_first_endpoint["preceding_shear"]),
            "bitwise carried tracers, energy, shear and clocks",
        )
        debit = np.minimum(before["EKE"].astype(L), dt * handoff["raw_eke_rate"].astype(L)) * (
            1 - 8 * L(np.finfo(float).eps)
        )
        eddy_rate = np.asarray(debit / dt, dtype=float)
        friction_rate = handoff["friction_rate"]
        host = dict(
            high=high,
            low=before["low"],
            mu=mu,
            kh=kh,
            h=h,
            d=d,
            width=width,
            pressure=np.abs(handoff["zt"]),
            bg=bg,
            energy=energy,
            preceding_shear=lagged_shear,
            source_rate=friction_rate + eddy_rate,
            outgoing_shear=handoff["outgoing_shear"],
            friction_rate=friction_rate,
            eke_rate=eddy_rate,
            resolved_face_loss_J=handoff["resolved_face_loss_J"],
            resolved_face_roundoff_J=handoff["resolved_face_roundoff_J"],
        )
        host.update(
            {
                key: np.asarray(settings[setting])
                for key, setting in (
                    ("dt_mom", "dt_mom"),
                    ("dt_tracer", "dt_tracer"),
                    ("gravity", "grav"),
                    ("rho0", "rho_0"),
                    ("ck", "c_k"),
                    ("ce", "c_eps"),
                    ("mxl_min", "mxl_min"),
                    ("mu_floor", "kappaM_min"),
                    ("mu_max", "kappaM_max"),
                    ("alpha_tke", "alpha_tke"),
                )
            }
        )
        check(
            np.all(
                abs(host["source_rate"].astype(L) - friction_rate.astype(L) - eddy_rate.astype(L))
                <= 500 * L(np.finfo(float).eps) * host["source_rate"]
            ),
            "work and finite eddy source used once",
        )
        report["inputs"] = snapshot("initial-physical-inputs", host)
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

        check(len(report["root_trials"]) <= 16, "original cap for this column")
        report["columns"].append(
            dict(
                index=column["index"],
                host=report["inputs"],
                root_trials=list(report["root_trials"]),
                independent_ODEs=report["independent_ODEs"],
                physical=entry,
            )
        )
        bank_weights = rho * area * width.astype(L)
        contributions.append(
            dict(
                turbulent_change=np.sum(bank_weights * (carry["energy"].astype(L) - before["energy"].astype(L))),
                eddy_change=np.sum(bank_weights * (carry["EKE"].astype(L) - before["EKE"].astype(L))),
                heat=L(entry["dissipation_J"]),
                conversion=L(entry["nonlinear_pressure_conversion_J"]),
                finite_enthalpy=L(entry["finite_enthalpy_change_J"]),
                face_loss=L(host["resolved_face_loss_J"]),
            )
        )
        check(
            float(carry["elapsed_source"]) == 2 * float(dt) and float(carry["elapsed_tracer"]) == 2 * float(tr),
            "equal momentum and tracer clocks at both endpoints",
        )
        start = arrays(origin["handoff"])
        host0 = arrays(prior["host"])
        consumed = start["EKE"].astype(L) - carry["EKE"].astype(L)
        debit_total = dt * (host0["eke_rate"].astype(L) + host["eke_rate"].astype(L))
        check(
            np.all(carry["EKE"] >= 0)
            and np.all(
                abs(consumed - debit_total) <= 500 * L(np.finfo(float).eps) * np.maximum(start["EKE"], debit_total)
            ),
            "two finite eddy debits counted once",
        )
        initial_ts = [[exact(v) for v in field] for field in start["high"]]
        final_ts = [[exact(a) + exact(b) for a, b in zip(hi, lo)] for hi, lo in zip(carry["high"], carry["low"])]
        for field0, field1, name in zip(initial_ts, final_ts, ("temperature", "salinity")):
            measure_mp = [exact(w) for w in h]
            error = abs(sum(w * (b - a) for w, a, b in zip(measure_mp, field0, field1)))
            scale = max(mp.mpf(1), abs(sum(w * a for w, a in zip(measure_mp, field0))))
            check(error <= mp.mpf("1e-12") * scale, "cumulative " + name + " inventory")
        enthalpy = finite_energy(*initial_ts, *final_ts, host["pressure"], h, host["rho0"], profile["area_t"], G)
        report["pressure_integrals"] += n
        p0 = prior["physical"]
        cumulative.append(
            dict(
                turbulent_change=np.sum(bank_weights * (carry["energy"].astype(L) - start["energy"].astype(L))),
                eddy_change=-np.sum(bank_weights * consumed),
                heat=L(entry["dissipation_J"]) + L(p0["dissipation_J"]),
                conversion=L(entry["nonlinear_pressure_conversion_J"]) + L(p0["nonlinear_pressure_conversion_J"]),
                finite_enthalpy=enthalpy,
            )
        )
        save()

    totals = {key: sum(item[key] for item in contributions) for key in contributions[0]}
    union_loss = L(stage["union_resolved_loss_J"])
    outside = L(stage["outside_patch_work_J"])
    check(
        abs(totals["face_loss"] + outside - union_loss) <= L(stage["ownership_bound_J"]),
        "independent combined ownership with exterior work subtracted once",
    )
    budget_error = (
        -union_loss
        + outside
        + totals["turbulent_change"]
        + totals["eddy_change"]
        + totals["heat"]
        - totals["conversion"]
        + totals["finite_enthalpy"]
    )
    bound = 2 * L(SPEC["PE_recovery_bound_J"])
    report["combined_budget"] = dict(
        residual_J=float(budget_error),
        bound_J=float(bound),
        inside_momentum_loss_J=float(union_loss - outside),
        exterior_work_J=float(outside),
        **{key + "_J": float(value) for key, value in totals.items()}
    )
    check(abs(budget_error) <= bound, "independent combined work, tracer and turbulence budget")
    cumulative_momentum = (
        union_loss + L(first_work["union_resolved_loss_J"]) - outside - L(first_work["outside_patch_work_J"])
    )
    total = {key: sum(term[key] for term in cumulative) for key in cumulative[0]}
    residual = (
        exact(
            -cumulative_momentum
            + total["turbulent_change"]
            + total["eddy_change"]
            + total["heat"]
            - total["conversion"]
        )
        + total["finite_enthalpy"]
    )
    cumulative_bound = 4 * L(SPEC["PE_recovery_bound_J"])
    report["cumulative_budget"] = dict(
        residual_J=float(residual),
        bound_J=float(cumulative_bound),
        inside_momentum_loss_J=float(cumulative_momentum),
        **{key + "_J": float(value) for key, value in total.items()}
    )
    check(abs(residual) <= exact(cumulative_bound), "independent total energy with both intervals and both columns")
    check(
        report["root_iterates"] <= 32
        and report["native_JVP_products"] == 40
        and report["native_conditionals"] <= 70
        and report["physical_roots"] == 2
        and report["MP_event_references"] == 2
        and report["full_law_ODEs"] == 4
        and report["MP_CN_solves"] == 4
        and report["pressure_integrals"] == 63
        and report["MP_work_density_evaluations"] == 76,
        "predeclared two-column numerical budget",
    )
    report.update(
        status="verified",
        stage="complete",
        two_interval_shared_face_mixing_verified=True,
        scope="Two staged intervals on actual adjacent columns with both evolved viscosities changing the shared momentum face. Shared work, boundary allocation and the cumulative patch budget are independently balanced.",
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
                "current_column",
                "root_iterates",
                "two_interval_shared_face_mixing_verified",
                "combined_budget",
                "error",
            )
        }
    )
)
if report["status"] != "verified":
    raise SystemExit(1)
