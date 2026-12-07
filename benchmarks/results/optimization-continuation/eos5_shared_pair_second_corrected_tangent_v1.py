"""Compare the complete two-interval sensitivity with the accepted positive mixing response."""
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
STEM = "eos5-shared-pair-second-corrected-tangent-v1"
SP = B / (STEM + "-specification.json")
OUT = B / (STEM + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(SP.read_text())
L = np.longdouble
report = dict(
    status="running",
    stage="admission",
    checks=[],
    physical_roots=0,
    columns=[],
    native_JVP_products=0,
    independent_phase_variations=0,
    independent_CN_tangent_solves=0,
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


try:
    checked(SPEC["producer"])
    for dependency in SPEC["sources"]:
        checked(dependency)
    cfg = checked(SPEC["configuration"])
    fn = next(n for n in ast.parse(cfg.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "configure")
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(cfg), "exec"), globals())
    sys.path.insert(0, SPEC["worktree"])
    configure("cpu")
    sys.path.insert(0, SPEC["mpmath_path"])
    import mpmath as mp
    import jax
    import jax.numpy as jnp
    from benchmarks.ad_demos.prepared_column_events import integrate_preceding_shear as preceding_event
    from benchmarks.ad_demos.prepared_column_native import _increments, _stability
    from eos5_column_reference_v2 import exact, functions
    from eos5_carried_tracer_variation_v1 import prepare_reference
    from eos5_carried_event_variation_v1 import event_reference

    def host_tree(values):
        return {k: np.asarray(v).copy() for k, v in values.items()}

    mp.mp.dps = 80
    G = functions(
        checked(SPEC["EOS_source"]).read_text(),
        types.SimpleNamespace(asarray=lambda x: x, sqrt=mp.sqrt, log=mp.log, maximum=max),
    )
    first = load(SPEC["first_horizon"])
    second = load(SPEC["second_horizon"])
    reconciliation = load(SPEC["second_energy_audit"])
    first_tangent = load(SPEC["first_corrected_tangent"])
    mechanical_proof = load(SPEC["corrected_momentum"])
    check(
        first["prospective_first_horizon_verified"]
        and reconciliation["two_interval_reconciled_and_verified"]
        and first_tangent["independent_paired_finite_check"]["verified"]
        and mechanical_proof["interval"] == 2
        and mechanical_proof["split_forecast_work_tangent_verified"],
        "same admitted second corrected roots and inherited derivative",
    )
    nominal, positive_case = (second["cases"][q]["coarse"]["new_intervals"][0] for q in ("0.0", "0.001"))
    previous = first["cases"]["0.0"]["coarse"][0]["columns"]
    inherited = [arrays(x["carry"]) for x in first_tangent["first_interval_carry"]["columns"]]
    mechanical = arrays(mechanical_proof["mechanical_carry"])
    report["mechanical_carry"] = mechanical_proof["mechanical_carry"]
    areas = {}
    with np.load(checked(SPEC["archive"]), allow_pickle=False) as archive:
        areas = dict(west=archive["area_t"][29, 5], east=archive["area_t"][30, 5])
    signed = positive_case["columns"]
    for i, (side, physical) in enumerate(zip(("west", "east"), nominal["columns"])):
        label = "corrected-" + side
        report.update(stage="physical_setup", side=side)
        host = arrays(physical["solver_inputs"])
        known = arrays(physical["accepted"])
        stored_event = arrays(physical["accepted_event"])
        host.update(mu=known["input_mu"], kh=known["input_kh"])
        dt, tr = (L(host[k]) for k in ("dt_mom", "dt_tracer"))
        check(
            dt == 900
            and tr == 43200
            and host["source_schedule"].shape[0] == 8
            and np.all(host["source_schedule"] - host["eke_rate"] >= 0),
            "original coarse clocks and admitted physical work in all eight phases",
        )
        weights = np.asarray(L(host["rho0"]) * L(areas[side]) * host["width"].astype(L) * tr, dtype=float)
        n = len(host["h"])
        rate_prime = mechanical[side + "_rate_tangent"]
        schedule_prime = mechanical[side + "_phase_rate_tangent"]
        variation_at_open = inherited[i]
        preceding_end = arrays(previous[i]["endpoint"])
        check(
            all(np.array_equal(host[k], preceding_end[k]) for k in ("high", "low", "energy", "preceding_shear")),
            "first corrected physical end feeds the second corrected opening",
        )
        check(np.all(variation_at_open["EKE"] == 0), "fixed finite eddy donor remains independent of this control")
        energy_prime = variation_at_open["energy"]
        shear_prime = variation_at_open["preceding_shear"]
        tracer_prime = np.stack((variation_at_open["T"], variation_at_open["S"]))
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
            opening_tracer = inputs["high"] + beta * jnp.asarray(tracer_prime)
            mu = inputs["mu"] * jnp.exp(q[:n])
            kh = jnp.concatenate((inputs["kh"][:-1] * jnp.exp(q[n:]), jnp.zeros(1, dtype=q.dtype)))
            cn = _increments(
                opening_tracer,
                inputs["low"],
                jnp.stack((kh, kh)),
                inputs["h"],
                inputs["d"],
                jnp.repeat(inputs["dt_tracer"], 2),
            )
            stability = _stability(
                opening_tracer,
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
                    inputs["preceding_shear"] + beta * jnp.asarray(shear_prime),
                    inputs["h"],
                    rate,
                    inputs["dt_mom"] / 8,
                    inputs["ck"],
                    inputs["ce"],
                    inputs["mxl_min"],
                    inputs["mu_floor"],
                    inputs["mu_max"],
                )

            E = incoming
            records = []
            for j in range(8):
                item = phase(E, scheduled[j], phase_fractions[j])
                E = item["end"]
                records.append(item)
            means = {key: sum(val[key] for val in records) / 8 for key in ("mean", "mean_mu", "mean_kh", "heat")}
            event = {f"phase{j}_{key}": val for j, item in enumerate(records) for key, val in item.items()}
            event.update(
                status=jnp.max(jnp.stack([t["status"] for t in records])),
                continuous_branch_certified=jnp.all(jnp.stack([t["continuous_branch_certified"] for t in records])),
            )
            out = dict(end=E, **means)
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
                    all(
                        np.array_equal(trace[f"phase{j}_segment_count"], stored_event[f"phase{j}_segment_count"])
                        for j in range(8)
                    )
                    and bool(trace["continuous_branch_certified"]),
                    "same actual events in each original provisional phase",
                )
                report["base"] = snapshot("base", base)
                report["trace"] = snapshot("base-events", trace)
                check(
                    int(trace["status"]) == 0 and np.max(np.abs(base["residual"])) <= 1e-13, "verified derivative base"
                )
                check(
                    all(
                        same(base[k], known[k])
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
        for phase in range(8):
            phase_host = dict(host, source_rate=host["source_schedule"][phase])
            reference, variation, setup = prepare_reference(
                phase_host, qbeta, endpoints, G, schedule_prime[phase], tracer_prime
            )
            variation["lagged_shear"] = list(map(exact, shear_prime))
            # Tracer geometry and stratification come from one full-interval implicit solve.
            # Physical phase boundaries are fixed in time.
            reference.update(total=exact(host["dt_mom"]) / 8, energy=incoming)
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
            p[key] = [sum(x) / 8 for x in zip(*(phase[key] for phase in phase_results))]
            tangent[key] = [sum(x) / 8 for x in zip(*(phase[key] for phase in phase_tangents))]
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
        credit = dt / 8 * np.sum(schedule_prime.astype(L), axis=0)
        ending = prediction["end"].astype(L)
        bank = ending - opening - credit - flow + mixing + heat
        bank_scale = np.max(abs(ending) + abs(opening) + abs(credit) + abs(flow) + abs(mixing) + abs(heat))
        check(np.max(abs(bank)) <= 500 * L(eps) * bank_scale, "original differentiated layer energy budget")
        positive = arrays(signed[i]["accepted"])
        for field in ("end", "Nnew", "mean_mu", "mean_kh", "work", "cn_delta"):
            secant = (positive[field].astype(L) - known[field].astype(L)) / 0.001
            expected = prediction[field]
            check(
                np.max(abs(secant - expected)) <= 1e-8 + 0.002 * np.max(abs(expected)),
                "retained positive actual corrected derivative " + field,
            )
        end_delta = prediction["cn_high"] + prediction["cn_low"]
        for series, expected in zip(end_delta, variation["cn"]):
            check(
                all(abs(exact(x) - y) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(y) for x, y in zip(series, expected)),
                "independent carried temperature and salinity directions",
            )

        def viscosity(E, N):
            raw = host["ck"] * jnp.sqrt(2.0) * jnp.sqrt(E) / jnp.sqrt(N) * jnp.sqrt(E)
            return jnp.maximum(host["mu_floor"], raw)

        e, N = map(jnp.asarray, (base["end"], base["Nnew"]))
        pE, pN = map(jnp.asarray, (prediction["end"], prediction["Nnew"]))
        mu, dmu = map(np.asarray, jax.jvp(viscosity, (e, N), (pE, pN)))
        for j in range(n):
            power = exact(host["ck"]) * p["end"][j] * mp.sqrt(2 / exact(base["Nnew"][j]))
            slope = power * (tangent["end"][j] / p["end"][j] - variation["Nnew"][j] / (2 * exact(base["Nnew"][j])))
            if power < exact(host["mu_floor"]):
                slope = mp.mpf(0)
            check(
                abs(exact(dmu[j]) - slope) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(slope),
                "original independent carried viscosity branch derivative",
            )
        report["columns"].append(
            dict(
                side=side,
                inputs=binary_inputs,
                carry=snapshot(
                    "tracer-carry-direction",
                    dict(
                        T=end_delta[0],
                        S=end_delta[1],
                        N=prediction["Nnew"],
                        energy=prediction["end"],
                        viscosity=mu,
                        viscosity_tangent=dmu,
                        preceding_shear=mechanical[side + "_shear_tangent"],
                        EKE=np.zeros_like(dmu),
                    ),
                ),
                corrected_root=physical["accepted"],
                corrected_endpoint=physical["endpoint"],
                phases=phase_stats,
                outputs=report["implicit_derivative"],
                linear_system=report["linear_system"],
                slope_J=float(prediction["work"]),
                independent_work_slope_error_J=work_error,
                differentiated_local_budget_max=float(np.max(abs(bank))),
            )
        )
        save()
        del compiled_product
        jax.clear_caches()

    check(
        report["native_JVP_products"] == 42
        and report["independent_phase_variations"] == 16
        and report["independent_CN_tangent_solves"] == 32
        and report["physical_roots"] == 0,
        "bounded original second-interval products and independent phases",
    )
    predicted = sum(exact(x["slope_J"]) for x in report["columns"])
    earlier = first_tangent["independent_paired_finite_check"]
    first_slope = mp.mpf(earlier["predicted_slope_J"])
    second_observed = [
        sum(
            mp.mpf(q["independent_density_work_interval_J"][i])
            - mp.mpf(p["independent_density_work_interval_J"][1 - i])
            for p, q in zip(nominal["columns"], positive_case["columns"])
        )
        / mp.mpf(".001")
        for i in (0, 1)
    ]
    cumulative_slope = first_slope + predicted
    cumulative_observed = [
        x + mp.mpf(y) for x, y in zip(second_observed, earlier["independent_positive_secant_bounds_J"])
    ]
    for response, witnesses, label in (
        (predicted, second_observed, "independent positive work slope in second corrected interval"),
        (cumulative_slope, cumulative_observed, "independent positive work slope over both corrected intervals"),
    ):
        bound = mp.mpf("1e-8") + mp.mpf(".002") * abs(response)
        check(witnesses[0] <= witnesses[1] and max(abs(x - response) for x in witnesses) <= bound, label)
    report.update(
        status="verified",
        stage="complete",
        two_positive_corrected_interval_tangent_verified=True,
        second_pair_work_slope_J=str(predicted),
        second_independent_positive_secant_bounds_J=list(map(str, second_observed)),
        two_interval_work_slope_J=str(cumulative_slope),
        two_interval_independent_positive_secant_bounds_J=list(map(str, cumulative_observed)),
        scope="Analytic directional derivative through both coarse corrected intervals on the actual fixed-exterior pair, with independently observed positive one-sided checks. Opposite-sign, finite Taylor orders and reusable Veros trajectory integration are separate gates.",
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
            for k in ("status", "stage", "second_pair_work_slope_J", "two_interval_work_slope_J", "error")
        }
    )
)
if report["status"] != "verified":
    raise SystemExit(1)
