"""Verify native split-phase viscosity and derivatives on accepted ocean states."""
from pathlib import Path
import ast
import hashlib
import json
import sys
import time
import traceback

import numpy as np

B = Path(__file__).resolve().parent
stem = "eos5-native-viscosity-windows-v2"
SP = B / (stem + "-specification.json")
side_to_check = sys.argv[1]
assert side_to_check in ("west", "east")
OUT = B / (stem + "-cpu") / side_to_check
OUT.mkdir(exist_ok=False)
SPEC = json.loads(SP.read_text())
started = time.perf_counter()
L = np.longdouble
report = dict(
    status="running",
    checks=[],
    cases={},
    new_outer_roots=0,
    phases=0,
    MP_exponentials=0,
    forward_products=0,
    reverse_products=0,
)


def ref(p):
    p = Path(p)
    with p.open("rb") as f:
        return dict(path=str(p), sha256=hashlib.file_digest(f, "sha256").hexdigest())


def checked(info):
    p = Path(info["path"])
    assert ref(p) == info, p
    return p


def load(info):
    return json.loads(checked(info).read_text())


def arrays(info):
    with np.load(checked(info), allow_pickle=False) as z:
        return dict(z)


def save():
    report["seconds"] = time.perf_counter() - started
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def check(v, name):
    report["checks"].append(dict(name=name, passed=bool(v)))
    save()
    assert v, name


try:
    checked(SPEC["producer"])
    checked(SPEC["worker"])
    for source in SPEC["sources"]:
        checked(source)
    cfg = checked(SPEC["configuration"])
    configure_fn = next(
        n for n in ast.parse(cfg.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "configure"
    )
    exec(compile(ast.Module(body=[configure_fn], type_ignores=[]), str(cfg), "exec"), globals())
    sys.path.insert(0, SPEC["worktree"])
    configure("cpu")
    sys.path.insert(0, SPEC["mpmath_path"])
    import jax
    import jax.numpy as jnp
    import mpmath as mp
    from benchmarks.ad_demos.prepared_column_events import (
        integrate_preceding_shear_halves,
        differentiable_preceding_shear_half_moments,
        MOMENT_FIELDS,
    )
    from eos5_column_reference_v2 import exact
    from eos5_dense_forecast_viscosity_v1 import phase_means
    from eos5_staged_variation_event_v1 import event_reference

    mp.mp.dps = 80
    settings = load(SPEC["historical_parent"])["response_settings"]
    verified = load(SPEC["energy_reconciliation"])
    check(verified["two_interval_reconciled_and_verified"], "admissible saved ocean forecasts")
    atl, atl2 = load(SPEC["first"]), load(SPEC["second"])
    with np.load(checked(SPEC["archive"]), allow_pickle=False) as z:
        areas = {side: float(z["area_t"][index]) for side, index in (("west", (29, 5)), ("east", (30, 5)))}

    @jax.jit
    def native(args):
        return integrate_preceding_shear_halves(*args)

    @jax.jit
    def forward(args, denergy, dsource):
        def local(e, s):
            pair = integrate_preceding_shear_halves(*(args[:6] + (e,) + args[7:9] + (s,) + args[10:]))
            return tuple(tuple(stage[key] for key in MOMENT_FIELDS) for stage in pair)

        return jax.jvp(local, (args[6], args[9]), (denergy, dsource))[1]

    @jax.jit
    def reverse(args, coefficient):
        def local(e, s):
            return differentiable_preceding_shear_half_moments(*(args[:6] + (e,) + args[7:9] + (s,) + args[10:]))

        _, pull = jax.vjp(local, args[6], args[9])
        return pull(coefficient)

    def allclose(value, ref):
        return all(abs(exact(a) - b) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(b) for a, b in zip(value, ref))

    for number, cases in enumerate((atl["cases"]["0.0"], atl2["cases"]["0.0"]), 1):
        for clock in ("coarse", "fine"):
            first_clock = cases[clock]
            window = (first_clock if number == 1 else first_clock["new_intervals"])[-1]
            for side, entry in zip(("west", "east"), window["forecast"]):
                if side != side_to_check:
                    continue
                label = f"{number}/{clock}/{side}"
                report["stage"] = label
                save()
                host = arrays(entry["solver_inputs"])
                out = arrays(entry["accepted"])
                trace = arrays(entry["accepted_event"])
                phase = max(range(4), key=lambda i: int(trace[f"phase{i}_segment_count"]))
                pre = f"phase{phase}_"
                dt = float(host["dt_mom"]) / 4
                full_tr = float(host["dt_tracer"]) / 4
                initial = trace[pre + "energy_path"][0]
                source = host["source_schedule"][phase]
                fraction = out["phase_fractions"][phase]
                args = tuple(
                    jnp.asarray(x, dtype=jnp.float64)
                    for x in (
                        out["N"],
                        out["Q"],
                        out["M"],
                        host["bg"],
                        fraction,
                        full_tr / dt,
                        initial,
                        host["preceding_shear"],
                        host["h"],
                        source,
                        dt,
                        host["ck"],
                        host["ce"],
                        host["mxl_min"],
                        host["mu_floor"],
                        host["mu_max"],
                    )
                )
                halves = tuple({key: np.asarray(val) for key, val in block.items()} for block in native(args))
                check(
                    all(int(x["status"]) == 0 and bool(x["continuous_branch_certified"]) for x in halves),
                    "both native subwindows independently admitted",
                )
                original_count = int(trace[pre + "segment_count"])
                times_old = np.cumsum(trace[pre + "segment_dt"][: original_count - 1])
                times_new = np.concatenate(
                    [
                        np.cumsum(h["segment_dt"][: int(h["segment_count"]) - 1]) + i * dt / 2
                        for i, h in enumerate(halves)
                    ]
                )
                check(
                    len(times_old) == len(times_new) and np.allclose(times_new, times_old, rtol=1e-11, atol=1e-12),
                    "split preserves each originally certified physical crossing",
                )
                split_exact = list(phase_means(host, out, trace, settings, 2))[2 * phase : 2 * phase + 2]
                check(
                    all(np.allclose(h["mean_mu"], m, rtol=1e-11, atol=1e-16) for h, m in zip(halves, split_exact)),
                    "native per-half viscosity matches original branch integration",
                )
                check(
                    all(
                        np.allclose((halves[0][f] + halves[1][f]) / 2, trace[pre + f], rtol=1e-11, atol=1e-16)
                        for f in MOMENT_FIELDS[1:]
                    )
                    and np.allclose(halves[1]["end"], trace[pre + "end"], rtol=1e-11, atol=1e-16),
                    "recombine the complete physical forecast",
                )
                for sub in halves:
                    d = L(dt) / 2
                    E = sub["energy_path"][0].astype(L)
                    increment = d * (out["Q"].astype(L) @ sub["mean"].astype(L))
                    rhs = increment + d * (
                        out["M"].astype(L) * sub["mean_mu"].astype(L)
                        + source.astype(L)
                        - L(full_tr / dt) * out["N"].astype(L) * sub["mean_kh"].astype(L)
                        - sub["heat"].astype(L)
                    )
                    budget = np.max(E + d * source.astype(L) + np.maximum(increment, 0))
                    check(
                        np.max(abs(sub["end"].astype(L) - E - rhs)) <= 500 * np.finfo(float).eps * budget,
                        "unchanged physical subwindow bank",
                    )
                base = dict(
                    n=len(initial),
                    N=list(map(exact, out["N"])),
                    M=list(map(exact, out["M"])),
                    Q=mp.matrix([[exact(x) for x in row] for row in out["Q"]]),
                    bg=list(map(exact, host["bg"])),
                    fraction=exact(fraction),
                    ratio=exact(full_tr / dt),
                    lagged_shear=list(map(exact, host["preceding_shear"])),
                    energy=list(map(exact, initial)),
                    eke_rate=list(map(exact, source)),
                    total=exact(dt) / 2,
                    ck=exact(host["ck"]),
                    ce=exact(host["ce"]),
                    mu_floor=exact(host["mu_floor"]),
                )
                weights = (
                    L(host["rho0"]) * L(areas[side]) * host["width"].astype(L) * L(full_tr) / 2 * out["N"].astype(L)
                )
                momentum = host["width"] / sum(host["width"])
                zeros = np.zeros_like(initial)
                cotangents = {
                    "viscosity": tuple((zeros, zeros, sign * momentum, zeros, zeros) for sign in (1, -1)),
                    "mixing_J": tuple((zeros, zeros, zeros, np.asarray(weights, dtype=float), zeros) for _ in (0, 1)),
                }
                gradients = {}
                for kind, score in cotangents.items():
                    gradients[kind] = tuple(np.asarray(g) for g in reverse(args, jax.tree.map(jnp.asarray, score)))
                    report["reverse_products"] += 1
                report["cases"][label] = observation = dict(phase=phase, crossings=original_count - 1, directions={})
                for label_direction, pe, ps in (
                    ("initial_energy", initial, np.zeros_like(source)),
                    ("phase_work", np.zeros_like(initial), source),
                ):
                    forward_values = forward(args, jnp.asarray(pe), jnp.asarray(ps))
                    report["forward_products"] += 1
                    perturb = dict(
                        energy=list(map(exact, pe)),
                        N=[mp.mpf(0)] * len(initial),
                        M=[mp.mpf(0)] * len(initial),
                        Q=mp.matrix(len(initial)),
                        fraction=mp.mpf(0),
                        rate=list(map(exact, ps)),
                    )
                    energy = base["energy"]
                    mp_tangents = []
                    for i, (local, dv) in enumerate(zip(halves, forward_values)):
                        truth, effect, stats = event_reference(dict(base, energy=energy), perturb, local)
                        check(
                            stats["maximum_event_continuity_gap"] <= 1e-13
                            and stats["minimum_event_transversality"] > 0,
                            "unchanged independent continuity and transversality",
                        )
                        check(
                            all(
                                allclose(local[f], truth[f]) and allclose(np.asarray(v), effect[f])
                                for f, v in zip(MOMENT_FIELDS, dv)
                            ),
                            "independent 80-digit forward moments and directions",
                        )
                        report["MP_exponentials"] += stats["MP_augmented_exponentials"]
                        energy = truth["end"]
                        perturb = dict(perturb, energy=effect["end"])
                        mp_tangents.append(effect)
                    errors = {}
                    for kind, score in cotangents.items():
                        ideal = sum(
                            exact(y) * d
                            for p, s in zip(mp_tangents, score)
                            for f, v in zip(MOMENT_FIELDS, s)
                            for y, d in zip(v, p[f])
                        )
                        adjoint = sum(
                            exact(g) * exact(d)
                            for gradient, seed in zip(gradients[kind], (pe, ps))
                            for g, d in zip(gradient, seed)
                        )
                        error = abs(adjoint - ideal)
                        tol = mp.mpf(".01") if kind == "mixing_J" else mp.mpf("1e-16") + mp.mpf("1e-11") * abs(ideal)
                        check(error <= tol, "original adjoint work or viscosity contraction accuracy")
                        errors[kind] = str(error)
                    observation["directions"][label_direction] = errors
                    save()
                report["phases"] += 1
    check(
        report["phases"] == 4
        and report["forward_products"] == 8
        and report["reverse_products"] == 8
        and report["new_outer_roots"] == 0,
        "bounded actual phases and native forward and reverse products",
    )
    report.update(
        status="verified",
        stage="complete",
        native_subwindow_derivatives_verified=True,
        scope="Four conditional saved forecast phases of one column, two controls per phase, and both half windows. Funding, density and transport are held at their verified phase values while initial TKE or source is varied.",
    )
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(
    json.dumps(
        {k: report.get(k) for k in ("status", "stage", "phases", "native_subwindow_derivatives_verified", "error")}
    )
)
if report["status"] != "verified":
    raise SystemExit(1)
