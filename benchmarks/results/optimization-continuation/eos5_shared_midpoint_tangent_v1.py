"""Advance the staged tracer column using independently resolved staggered friction work."""
import os

os.environ["JAX_PLATFORMS"] = "cpu"
from pathlib import Path
import json, hashlib, time as clock, traceback, sys, ast
import numpy as np

B = Path(__file__).resolve().parent
SP = B / "eos5-shared-midpoint-tangent-v1-specification.json"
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
from eos5_column_reference_v2 import functions
import types, zipfile

OUT = B / "eos5-shared-midpoint-tangent-v1-cpu"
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


from eos5_staged_variation_prepare_v1 import prepare_reference
from eos5_staged_variation_event_v1 import event_reference
from eos5_column_reference_v2 import exact

try:
    checked(SPEC["producer"])
    for dep in SPEC["sources"]:
        checked(dep)
    root = load(SPEC["predictor_root"])
    source = load(SPEC["early_work"])
    stage = load(SPEC["predictor_momentum"])
    midpoint = load(SPEC["midpoint_diagnostic"])
    check(
        root["shared_face_mixing_verified"]
        and source["early_work_tangent_verified"]
        and stage["shared_face_work_verified"]
        and midpoint["shared_face_work_verified"],
        "original physical half-step and early work derivatives",
    )
    moment = arrays(source["output"])
    historical = load(SPEC["historical_parent"])
    text = checked(SPEC["EOS_source"]).read_text()
    G = functions(text, types.SimpleNamespace(asarray=lambda x: x, sqrt=mp.sqrt, log=mp.log, maximum=max))
    report["columns"] = []
    for i, col in enumerate(root["columns"]):
        side = ("west", "east")[i]
        label = side + "-midpoint"
        report["side"] = side
        host = arrays(col["host"])
        known = arrays(col["physical"]["accepted"])
        host.update(mu=known["input_mu"], kh=known["input_kh"])
        handoff = arrays(stage["columns"][i]["handoff"])
        check(
            col["index"] == stage["columns"][i]["index"] == midpoint["columns"][i]["index"],
            "same physical predictor column",
        )
        dt, tr = L(host["dt_mom"]), L(host["dt_tracer"])
        check(
            dt == 450 and tr == 21600 and np.array_equal(handoff["friction_rate"], moment[side + "_rate"]),
            "original predictor clocks and source",
        )
        energy_prime = host["energy"] if i == 0 else np.zeros_like(host["energy"])
        rate_prime = moment[side + "_rate_tangent"]
        weight = L(host["rho0"]) * L(handoff["area"])
        weights = np.asarray(weight * host["width"].astype(L) * tr, dtype=float)
        n = len(host["h"])
        lagged_shear = host["preceding_shear"]
        binary_inputs = snapshot("predictor-inputs", host)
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

        def evaluate(q, beta):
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
            source = inputs["source_rate"] + beta * jnp.asarray(rate_prime)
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
                inputs["energy"] + beta * jnp.asarray(energy_prime),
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

        size = 2 * n - 1
        q0 = jnp.zeros(size, dtype=jnp.float64)
        beta0 = jnp.float64(0)
        report["stage"] = "implicit-derivative"
        save()

        def product(q, beta, dq, dbeta):
            return jax.jvp(evaluate, (q, beta), (dq, dbeta), has_aux=True)

        compiled_product = jax.jit(product).lower(q0, beta0, q0, beta0).compile()
        columns = []
        base = None
        for column in range(size + 1):
            dq = jnp.asarray(np.eye(size)[column]) if column < size else q0
            dbeta = beta0 if column < size else jnp.float64(1)
            state, tangent, trace = map(host_tree, compiled_product(q0, beta0, dq, dbeta))
            report["native_JVP_products"] += 1
            if base is None:
                base = state
                report["base"] = snapshot("base", base)
                report["trace"] = snapshot("base-events", trace)
                check(
                    int(trace["status"]) == 0 and np.max(np.abs(base["residual"])) <= 1e-13, "verified derivative base"
                )
                check(
                    all(
                        np.array_equal(base[k], known[k])
                        for k in ("N", "M", "Q", "cn_high", "cn_low", "cn_delta", "input_mu", "input_kh")
                    ),
                    "identical finite-step preparation at derivative base",
                )
                check(
                    abs(L(base["work"]) - L(known["work"]) + L(col["physical"]["independent_observer_work_error_J"]))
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
        endpoints = arrays(col["physical"]["CN_reference"])
        reference_base, variation, diagnostics = prepare_reference(host, qbeta, endpoints, G, rate_prime)
        reference_base["lagged_shear"] = [exact(x) for x in lagged_shear]
        variation["energy"] = [exact(x) for x in energy_prime]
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
            exact(weights[j])
            * (variation["N"][j] * primal["mean_kh"][j] + reference_base["N"][j] * tangent["mean_kh"][j])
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
        mixing = tr * (
            prediction["input_kh"].astype(L) * base["N"].astype(L)
            + base["input_kh"].astype(L) * prediction["N"].astype(L)
        )
        heat = dt * prediction["heat"].astype(L)
        bank = prediction["end"].astype(L) - energy_prime.astype(L) - dt * rate_prime.astype(L) - flow + mixing + heat
        bank_scale = np.max(
            abs(prediction["end"].astype(L))
            + abs(energy_prime.astype(L))
            + abs(dt * rate_prime.astype(L))
            + abs(flow)
            + abs(mixing)
            + abs(heat)
        )
        check(
            np.max(abs(bank)) <= 500 * L(eps) * bank_scale,
            "original differentiated energy budget with one new work source",
        )

        def viscosity(E, N):
            unbounded = jnp.sqrt(2.0) * jnp.sqrt(E) / jnp.sqrt(N)
            return jnp.maximum(host["mu_floor"], jnp.minimum(host["mu_max"], host["ck"] * unbounded * jnp.sqrt(E)))

        accepted = (jnp.asarray(base["end"]), jnp.asarray(base["Nnew"]))
        direction = (jnp.asarray(prediction["end"]), jnp.asarray(prediction["Nnew"]))
        applied, nu_tangent = jax.jvp(viscosity, accepted, direction)
        applied, nu_tangent = np.asarray(applied), np.asarray(nu_tangent)
        target = arrays(midpoint["columns"][i]["handoff"])["incoming_viscosity"]
        free = np.sqrt(2 * base["end"] / base["Nnew"])
        raw = float(host["ck"]) * free * np.sqrt(base["end"])
        check(
            np.all(free > host["mxl_min"])
            and np.max(free) < np.min(host["h"])
            and np.all(raw < host["mu_max"])
            and np.allclose(applied, target, rtol=1e-12, atol=1e-16),
            "causal midpoint viscosity uses the exact native active branches",
        )
        # Compare the viscosity with independent variational energy and stratification.
        reference_derivative = []
        for k in range(n):
            E = primal["end"][k]
            Nnew = exact(base["Nnew"][k])
            mu = exact(host["ck"]) * E * mp.sqrt(2 / Nnew)
            slope = mu * (tangent["end"][k] / E - variation["Nnew"][k] / (2 * Nnew))
            reference_derivative.append(slope if raw[k] > host["mu_floor"] else mp.mpf(0))
        check(
            all(
                abs(exact(a) - b) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(b)
                for a, b in zip(nu_tangent, reference_derivative)
            ),
            "independent derivative of midpoint applied viscosity",
        )
        saved = []
        for beta in ("0.001", "-0.001"):
            item = load(SPEC["signed_predictor_roots"][beta])["columns"][i]
            physical = arrays(item["physical"]["accepted"])
            diagnostic = load(SPEC["signed_midpoint_diagnostics"][beta])["columns"][i]
            mu = arrays(diagnostic["handoff"])["incoming_viscosity"]
            saved.append((physical, mu))
        for field in ("end", "Nnew", "mean_mu", "mean_kh", "work"):
            fd = (saved[0][0][field] - saved[1][0][field]) / 0.002
            expected = prediction[field]
            check(
                np.max(abs(fd - expected)) <= 1e-8 + 0.002 * np.max(abs(expected)),
                "original ±0.001 midpoint finite check " + field,
            )
        fd = (saved[0][1] - saved[1][1]) / 0.002
        check(
            np.max(abs(fd - nu_tangent)) <= 1e-8 + 0.002 * np.max(abs(nu_tangent)),
            "original ±0.001 applied-viscosity finite check",
        )
        report["columns"].append(
            dict(
                index=col["index"],
                inputs=binary_inputs,
                tangent=report["implicit_derivative"],
                independent_work_derivative_error_J=report["independent_work_derivative_error_J"],
                viscosity=snapshot(
                    "midpoint-physical-viscosity",
                    dict(
                        viscosity=target,
                        tangent=nu_tangent,
                        independent=np.asarray([str(x) for x in reference_derivative]),
                    ),
                ),
            )
        )
        save()
    check(
        report["native_JVP_products"] == 42 and report["physical_roots"] == 0, "bounded two-column predictor derivative"
    )
    report.update(
        status="verified",
        stage="complete",
        bilateral_midpoint_tangent_verified=True,
        scope="Two verified half-step implicit roots and causal native midpoint viscosities. Full scheduled correction and finite ±0.0003 still require their own checks.",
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
                "side",
                "bilateral_midpoint_tangent_verified",
                "independent_work_derivative_error_J",
                "error",
            )
        }
    )
)
if report["status"] != "verified":
    raise SystemExit(1)
