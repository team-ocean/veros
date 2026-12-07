"""Check that the reusable preceding-shear integrator preserves the paired sensitivity."""
from pathlib import Path
import ast
import hashlib
import json
import os
import sys
import time
import traceback
import numpy as np

os.environ["JAX_PLATFORMS"] = "cpu"
B = Path(__file__).resolve().parent
SP = B / "eos5-shared-preceding-shear-reuse-v2-specification.json"
OUT = B / "eos5-shared-preceding-shear-reuse-v2-cpu"
OUT.mkdir(exist_ok=False)
SPEC = json.loads(SP.read_text())
start = time.perf_counter()
L = np.longdouble
report = dict(status="running", checks=[], native_primal_phases=0, forward_products=0, reverse_work_products=0, roots=0)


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
        return dict(z)


def save():
    report["seconds"] = time.perf_counter() - start
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(v, name):
    report["checks"].append(dict(name=name, passed=bool(v)))
    assert v, name


try:
    checked(SPEC["producer"])
    checked(SPEC["compiled_diffusion"])
    for dep in SPEC["sources"]:
        checked(dep)
    sys.path.insert(0, SPEC["worktree"])
    p = checked(SPEC["configuration"])
    configure_node = next(
        n for n in ast.parse(p.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "configure"
    )
    exec(compile(ast.Module(body=[configure_node], type_ignores=[]), str(p), "exec"), globals())
    configure("cpu")
    import jax
    import jax.numpy as jnp
    from benchmarks.ad_demos.prepared_column_native import _increments, _stability
    from benchmarks.ad_demos.prepared_column_events import (
        integrate_preceding_shear,
        differentiable_preceding_shear_moments,
        MOMENT_FIELDS,
    )

    proof = load(SPEC["corrector_tangent"])
    finite_result = load(SPEC["finite_controls"])
    pair = load(SPEC["bilateral"])
    work = load(SPEC["work_tangents"])
    check(
        proof["bilateral_scheduled_mixing_tangent_verified"]
        and finite_result["original_bilateral_finite_controls_verified"]
        and pair["bilateral_scheduled_energy_verified"]
        and work["full_work_tangent_verified"],
        "accepted signed physical and variational evidence",
    )
    small = {k: load(v["corrected"])["cases"] for k, v in finite_result["cases"].items()}
    rates = arrays(work["output"])
    report["columns"] = {}
    for i, side in enumerate(("west", "east")):
        column = proof["columns"][i]
        canonical = pair["cases"] if i == 0 else {k: load(v)["cases"][k] for k, v in SPEC["east"].items()}
        trials = canonical | {k: v[side] for k, v in small.items()}
        schedule_prime = np.stack(tuple(rates[f"{side}_{p}_rate_tangent"] for p in ("early", "late")))
        rate_prime = rates[f"{side}_full_rate_tangent"]
        result = dict(controls={})
        report["columns"][side] = result
        for beta, item in trials.items():
            report.update(stage="replay", side=side, beta=beta)
            save()
            host = arrays(item["inputs"])
            accepted = arrays(item["physical"]["accepted"])
            event = arrays(item["physical"]["accepted_event"])
            host.update(mu=accepted["input_mu"], kh=accepted["input_kh"])
            n = len(host["h"])
            energy_prime = host["energy"] if i == 0 else np.zeros_like(host["energy"])
            weights = np.asarray(
                L(host["rho0"]) * L(SPEC["areas"][i]) * host["width"].astype(L) * L(host["dt_tracer"]), dtype=float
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

            def evaluate(q, beta, *, reverse=False):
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
                    args = (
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
                    if reverse:
                        return dict(zip(MOMENT_FIELDS, differentiable_preceding_shear_moments(*args)))
                    return integrate_preceding_shear(*args)

                first = phase(incoming, scheduled[0], phase_fractions[0])
                second = phase(first["end"], scheduled[1], phase_fractions[1])
                means = {key: (first[key] + second[key]) / 2 for key in ("mean", "mean_mu", "mean_kh", "heat")}
                event = (
                    {}
                    if reverse
                    else {
                        **{f"phase0_{key}": value for key, value in first.items()},
                        **{f"phase1_{key}": value for key, value in second.items()},
                        "status": jnp.maximum(first["status"], second["status"]),
                        "continuous_branch_certified": first["continuous_branch_certified"]
                        & second["continuous_branch_certified"],
                    }
                )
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
                    residual=jnp.concatenate(
                        (jnp.log(means["mean_mu"] / mu), jnp.log(means["mean_kh"][:-1] / kh[:-1]))
                    ),
                    work=jnp.vdot(jnp.asarray(weights), N * means["mean_kh"]),
                    cn_delta=cn["delta"],
                    cn_high=cn["high"],
                    cn_low=cn["low"],
                    input_mu=mu,
                    input_kh=kh,
                    incoming_energy=incoming,
                )
                return out, event

            q0 = jnp.zeros(2 * n - 1, dtype=jnp.float64)
            zero = jnp.float64(0)
            state, trace = jax.jit(evaluate)(q0, zero)
            report["native_primal_phases"] += 2
            check(int(trace["status"]) == 0 and bool(trace["continuous_branch_certified"]), "paired event admission")
            check(
                abs(L(state["work"]) - L(accepted["work"])) <= L(".01")
                and np.max(abs(np.asarray(state["residual"]))) <= 1e-13
                and np.array_equal(state["cn_delta"], accepted["cn_delta"]),
                "original implicit residual, work and tracer state",
            )
            for phase in range(2):
                prefix = f"phase{phase}_"
                nseg = int(event[prefix + "segment_count"])
                check(
                    nseg == int(trace[prefix + "segment_count"])
                    and np.array_equal(
                        trace[prefix + "segment_event_threshold"], event[prefix + "segment_event_threshold"]
                    )
                    and np.allclose(
                        trace[prefix + "segment_dt"][:nseg], event[prefix + "segment_dt"][:nseg], rtol=1e-11, atol=1e-13
                    ),
                    "same physical segment transitions and times",
                )
                for field in MOMENT_FIELDS:
                    k = prefix + field
                    check(np.allclose(trace[k], event[k], rtol=1e-11, atol=1e-16), "original phase moment " + field)
            result["controls"][beta] = dict(mixing_work_J=float(state["work"]))
            if beta != "0.0":
                continue
            dq = jnp.asarray(arrays(column["linear_system"])["qbeta"])
            expected = arrays(column["outputs"])
            _, tangent, _ = jax.jit(lambda: jax.jvp(evaluate, (q0, zero), (dq, jnp.ones_like(zero)), has_aux=True))()
            report["forward_products"] += 1
            for f in (*MOMENT_FIELDS, "N", "cn_delta"):
                check(np.allclose(tangent[f], expected[f], rtol=1e-11, atol=1e-16), "original directional moment " + f)
            adjoint_work = jax.jit(jax.value_and_grad(lambda beta: evaluate(beta * dq, beta, reverse=True)[0]["work"]))(
                zero
            )
            report["reverse_work_products"] += 1
            check(
                all(abs(L(x) - L(y)) <= L(".01") for x, y in zip(adjoint_work, (accepted["work"], expected["work"]))),
                "scheduled reverse work matches independent tangent through phase handoff",
            )
            result["reverse_work_slope_J"] = float(adjoint_work[1])
    check(
        report["native_primal_phases"] == 20
        and report["forward_products"] == 2
        and report["reverse_work_products"] == 2,
        "bounded reusable phase parity and two chained work adjoints",
    )
    report.update(
        status="verified",
        stage="complete",
        reusable_preceding_shear_verified=True,
        scope="Reusable event stages preserve all accepted paired primal profiles and chained directed work at the frozen nonlinear roots. A reusable paired outer solve and coupled Veros integration remain separate.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "side", "beta", "native_primal_phases", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
