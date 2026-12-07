"""Verify the derivative of both corrected tracer mixing steps with scheduled friction work."""
import os

os.environ["JAX_PLATFORMS"] = "cpu"
from pathlib import Path
import json, hashlib, time as clock, traceback, sys, ast
import numpy as np

B = Path(__file__).resolve().parent
SP = B / "eos5-shared-corrector-tangent-v1-specification.json"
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

OUT = B / "eos5-shared-corrector-tangent-v1-cpu"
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
    pair = load(SPEC["bilateral"])
    work = load(SPEC["work_tangent"])
    check(
        pair["bilateral_scheduled_energy_verified"] and work["full_work_tangent_verified"],
        "verified bilateral budget and both stage work derivatives",
    )
    inputs_with_tangents = arrays(work["output"])
    text = checked(SPEC["EOS_source"]).read_text()
    G = functions(text, types.SimpleNamespace(asarray=lambda x: x, sqrt=mp.sqrt, log=mp.log, maximum=max))
    momentum = load(SPEC["full_momentum"])
    report["columns"] = []
    report["independent_CN_tangent_solves"] = 0
    report["independent_phase_variations"] = 0
    for i, side in enumerate(("west", "east")):
        label = side + "-corrector"
        report["side"] = side
        signed = pair["cases"] if i == 0 else {beta: load(v)["cases"][beta] for beta, v in SPEC["east"].items()}
        item = signed["0.0"]
        physical = item["physical"]
        host = arrays(item["inputs"])
        known = arrays(physical["accepted"])
        stored_event = arrays(physical["accepted_event"])
        host.update(mu=known["input_mu"], kh=known["input_kh"])
        handoff = arrays(momentum["columns"][i]["handoff"])
        dt, tr = L(host["dt_mom"]), L(host["dt_tracer"])
        check(
            dt == 900 and tr == 43200 and np.array_equal(handoff["friction_rate"], host["friction_rate"]),
            "original full-step clocks and measured work",
        )
        energy_prime = host["energy"] if i == 0 else np.zeros_like(host["energy"])
        schedule_prime = np.stack(
            [inputs_with_tangents[side + "_" + phase + "_rate_tangent"] for phase in ("early", "late")]
        )
        rate_prime = inputs_with_tangents[side + "_full_rate_tangent"]
        check(
            np.array_equal(host["friction_rate"], inputs_with_tangents[side + "_full_rate"]),
            "same verified rate sensitivity base",
        )
        saved_rates = np.stack([inputs_with_tangents[side + "_" + phase + "_rate"] for phase in ("early", "late")])
        check(
            np.allclose(saved_rates + host["eke_rate"], host["source_schedule"], rtol=1e-15, atol=0),
            "same nonnegative timed work and retained eddy source",
        )
        weights = np.asarray(L(host["rho0"]) * L(handoff["area"]) * host["width"].astype(L) * tr, dtype=float)
        n = len(host["h"])
        binary_inputs = snapshot("inputs", host)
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
            scheduled = inputs["source_schedule"] + beta * jnp.asarray(schedule_prime)
            incoming = inputs["energy"] + beta * jnp.asarray(energy_prime)
            bg = inputs["bg"]
            phase_fractions = jnp.minimum(1.0, jnp.min(scheduled[:, :-1] / (ratio * bg[:-1] * N[:-1]), axis=1))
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

            first = phase(incoming, scheduled[0], phase_fractions[0])
            second = phase(first["end"], scheduled[1], phase_fractions[1])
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
                incoming_energy=incoming,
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
                check(
                    np.array_equal(trace["phase0_segment_count"], stored_event["phase0_segment_count"])
                    and np.array_equal(trace["phase1_segment_count"], stored_event["phase1_segment_count"]),
                    "unchanged accepted event counts in both physical phases",
                )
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
                    abs(L(base["work"]) - L(known["work"]) + L(physical["independent_observer_work_error_J"]))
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

        report["stage"] = "independent scheduled variation"
        endpoints = arrays(physical["CN_reference"])
        phase_results = []
        phase_tangents = []
        phase_stats = []
        incoming = [exact(x) for x in host["energy"]]
        direction = [exact(x) for x in energy_prime]
        for phase in range(2):
            phase_host = dict(host, source_rate=host["source_schedule"][phase])
            reference, variation, setup = prepare_reference(phase_host, qbeta, endpoints, G, schedule_prime[phase])
            # Tracer geometry and stratification come from one full-interval implicit solve.
            # The two turbulence budgets have a fixed physical switch halfway through it.
            reference.update(total=exact(host["dt_mom"]) / 2, energy=incoming)
            variation["energy"] = direction
            phase_event = {
                k.removeprefix(f"phase{phase}_"): v for k, v in trace.items() if k.startswith(f"phase{phase}_")
            }
            p, t, stats = event_reference(reference, variation, phase_event)
            report["independent_CN_tangent_solves"] += setup["MP_CN_tangent_solves"]
            report["independent_phase_variations"] += 1
            check(
                stats["maximum_event_continuity_gap"] <= 1e-13 and stats["minimum_event_transversality"] > 0,
                "original event continuity and transversality within each phase",
            )
            check(
                abs(exact(base["phase_fractions"][phase]) - reference["fraction"]) <= mp.mpf("1e-13")
                and abs(exact(prediction["phase_fractions"][phase]) - variation["fraction"]) <= mp.mpf("1e-13"),
                "independent background funding and its derivative",
            )
            incoming, direction = p["end"], t["end"]
            phase_results.append(p)
            phase_tangents.append(t)
            phase_stats.append(dict(**setup, **stats))
        p = dict(end=incoming)
        tangent = dict(end=direction)
        for key in ("mean", "mean_mu", "mean_kh", "heat"):
            p[key] = [(a + b) / 2 for a, b in zip(phase_results[0][key], phase_results[1][key])]
            tangent[key] = [(a + b) / 2 for a, b in zip(phase_tangents[0][key], phase_tangents[1][key])]
        for key in ("end", "mean", "mean_mu", "mean_kh", "heat"):
            check(
                all(
                    abs(exact(x) - y) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(y)
                    for x, y in zip(prediction[key], tangent[key])
                ),
                "independent scheduled derivative " + key,
            )
        work_ref = sum(
            exact(weights[j]) * (variation["N"][j] * p["mean_kh"][j] + reference["N"][j] * tangent["mean_kh"][j])
            for j in range(n)
        )
        residual_ref = [tangent["mean_mu"][j] / p["mean_mu"][j] - exact(qbeta[j]) for j in range(n)] + [
            tangent["mean_kh"][j] / p["mean_kh"][j] - exact(qbeta[n + j]) for j in range(n - 1)
        ]
        work_error = float(exact(prediction["work"]) - work_ref)
        check(
            abs(work_error) <= 0.01 and max(map(abs, residual_ref)) <= mp.mpf("1e-13"),
            "original independent tracer work and linearized residual",
        )
        flow = dt * (
            prediction["Q"].astype(L) @ base["mean"].astype(L) + base["Q"].astype(L) @ prediction["mean"].astype(L)
        )
        mixing = tr * (
            prediction["input_kh"].astype(L) * base["N"].astype(L)
            + base["input_kh"].astype(L) * prediction["N"].astype(L)
        )
        heat = dt * prediction["heat"].astype(L)
        opening = energy_prime.astype(L)
        credit = dt / 2 * np.sum(schedule_prime.astype(L), axis=0)
        ending = prediction["end"].astype(L)
        bank = ending - opening - credit - flow + mixing + heat
        bank_scale = np.max(abs(ending) + abs(opening) + abs(credit) + abs(flow) + abs(mixing) + abs(heat))
        check(np.max(abs(bank)) <= 500 * L(eps) * bank_scale, "original differentiated layer energy budget")
        finite = [arrays(signed[beta]["physical"]["accepted"]) for beta in ("0.001", "-0.001")]
        for field in ("end", "Nnew", "mean_mu", "mean_kh", "work"):
            central = (finite[0][field].astype(L) - finite[1][field].astype(L)) / 0.002
            expected = prediction[field]
            check(
                np.max(abs(central - expected)) <= 1e-8 + 0.002 * np.max(abs(expected)),
                "original ±0.001 scheduled mixing centered response " + field,
            )
        report["columns"].append(
            dict(
                side=side,
                inputs=binary_inputs,
                phases=phase_stats,
                outputs=report["implicit_derivative"],
                linear_system=report["linear_system"],
                slope_J=float(prediction["work"]),
                independent_work_slope_error_J=work_error,
                differentiated_local_budget_max=float(np.max(abs(bank))),
            )
        )
        save()
    check(
        report["native_JVP_products"] == 42
        and report["physical_roots"] == 0
        and report["independent_phase_variations"] == 4
        and report["independent_CN_tangent_solves"] == 8,
        "bounded two-column scheduled derivative",
    )
    report.update(
        status="verified",
        stage="complete",
        bilateral_scheduled_mixing_tangent_verified=True,
        scope="Corrected physical sensitivity and original larger signed controls. The original smaller controls and resolved Taylor tests remain open.",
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
            for key in ("status", "stage", "side", "error", "bilateral_scheduled_mixing_tangent_verified")
        }
    )
)
if report["status"] != "verified":
    raise SystemExit(1)
