"""Differentiate saved positive-energy upward and downward mixing events."""
import os

os.environ["JAX_PLATFORMS"] = "cpu"
from pathlib import Path
import json, hashlib, time as clock, traceback, sys, ast
import numpy as np

B = Path(__file__).resolve().parent
SP = B / "eos5-unclamped-event-reverse-v1-specification.json"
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

OUT = B / "eos5-unclamped-event-reverse-v1-cpu"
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


from types import FunctionType
from benchmarks.ad_demos import prepared_column_events as public
from eos5_jax_floored_bidir_events_v1 import integrate as floored_bidir
from eos5_jax_preceding_shear_events_v2 import integrate as shear_bidir, _coefficients as shear_coefficients
from eos5_floored_bidir_energy_variation_v1 import tangent_reference
from eos5_preceding_shear_variation_v1 import event_reference
from eos5_column_reference_v2 import exact

FIELDS = public.MOMENT_FIELDS
EVENT_NAMES = (
    "N",
    "Q",
    "M",
    "bg",
    "fraction",
    "ratio",
    "energy",
    "previous",
    "h",
    "eke_rate",
    "total",
    "ck",
    "ce",
    "mxl_min",
    "mu_floor",
    "mu_max",
)


def event_input(host, values, history):
    data = dict(
        host,
        N=values["N"],
        Q=values["Q"],
        M=values["M"],
        fraction=values["fraction"],
        previous=history,
        total=host["dt_mom"],
        ratio=host["dt_tracer"] / host["dt_mom"],
    )
    return {key: data[key] for key in EVENT_NAMES}


try:
    checked(SPEC["producer"])
    for dep in SPEC["sources"]:
        checked(dep)
    cross = load(SPEC["current_upward"])
    match = load(SPEC["current_failed_screen"])
    history = load(SPEC["preceding_failed_screen"])
    shear = load(SPEC["preceding_upward"])
    first = load(SPEC["first_step"])
    cases = {
        "current_upward": (arrays(match["inputs"]), arrays(cross["moments"]), arrays(cross["events"]), None),
        "preceding_upward": (
            arrays(shear["inputs"]),
            arrays(shear["accepted"]),
            arrays(shear["accepted_event"]),
            arrays(history["lagged_shear"])["lagged_shear"],
        ),
        "current_downward": (
            arrays(history["models"]["current_viscosity"]["inputs"]),
            arrays(history["models"]["current_viscosity"]["accepted"]),
            arrays(history["models"]["current_viscosity"]["accepted_event"]),
            None,
        ),
    }
    report["cases"] = {}
    report["native_VJP_products"] = 0
    report["primal_replays"] = 0
    for label, (host, known, retained_trace, shear_history) in cases.items():
        report["stage"] = label
        report["cases"][label] = stage = {}
        is_shear = shear_history is not None
        data = event_input(host, known, shear_history if is_shear else host["previous"])
        args = tuple(jnp.asarray(data[key]) for key in EVENT_NAMES)
        integrate = shear_bidir if is_shear else floored_bidir
        if is_shear:
            replay = FunctionType(
                public._replay.__code__, dict(public._replay.__globals__, _coefficients=shear_coefficients)
            )
        else:
            replay = public._replay

        def full(beta):
            trial = args[:6] + (args[6] * jnp.exp(beta),) + args[7:]
            trace = integrate(*trial)
            return tuple(trace[k] for k in FIELDS), trace

        beta = jnp.asarray(0.0, dtype=jnp.float64)
        native, derivative, trace = jax.jit(lambda b: jax.jvp(full, (b,), (jnp.ones_like(b),), has_aux=True))(beta)
        native, derivative, trace = tuple(map(np.asarray, native)), tuple(map(np.asarray, derivative)), host_tree(trace)
        report["native_JVP_products"] += 1
        count = int(trace["segment_count"])
        events = trace["segment_event_threshold"][:count]
        start = trace["energy_path"][:count]
        directions = np.where(events > 0, np.where(start < events, 1, -1), 0)
        expect_up = label.endswith("upward")
        check(
            int(trace["status"]) == 0
            and count == int(retained_trace["segment_count"])
            and bool(np.any(directions == 1)) == expect_up
            and (expect_up or np.any(directions == -1)),
            "retained crossing count and direction",
        )
        stage["events"] = snapshot("forward-trace", trace)
        stage["direction"] = directions.tolist()
        for key, actual in zip(FIELDS, native):
            check(np.all(np.abs(actual - known[key]) <= 1e-16 + 1e-11 * np.abs(known[key])), "retained moment " + key)
        dt = jnp.asarray(trace["segment_dt"])
        probes = jnp.asarray((trace["energy_path"][:-1] + trace["energy_path"][1:]) / 2)
        replay_at = jax.jit(lambda values: replay(values, dt, count, probes, floored_history=True))
        replay1 = tuple(map(np.asarray, replay_at(args)))
        replay2 = tuple(map(np.asarray, replay_at(args)))
        report["primal_replays"] += 2
        check(all(np.array_equal(a, b) for a, b in zip(replay1, replay2)), "deterministic replay")
        for key, a, b in zip(FIELDS, native, replay1):
            check(np.all(np.abs(a - b) <= 1e-16 + 1e-11 * np.abs(a)), "same replayed moment " + key)
        if is_shear:
            n = len(data["N"])
            base = {key: [exact(x) for x in data[key]] for key in ("N", "M", "bg", "energy", "eke_rate")}
            base.update(
                n=n,
                Q=mp.matrix([[exact(x) for x in row] for row in data["Q"]]),
                lagged_shear=[exact(x) for x in data["previous"]],
                **{key: exact(data[key]) for key in ("total", "ck", "ce", "mu_floor", "fraction", "ratio")}
            )
            variation = dict(
                energy=base["energy"], N=[mp.mpf(0)] * n, M=[mp.mpf(0)] * n, Q=mp.matrix(n, n), fraction=mp.mpf(0)
            )
            _, truth, stats = event_reference(base, variation, trace)
            continuity = stats["maximum_event_continuity_gap"]
            transversality = stats["minimum_event_transversality"]
        else:
            truth, stats = tangent_reference(dict(segment_probe=np.asarray(probes)), trace, data)
            truth = {key: [mp.mpf(str(x)) for x in values] for key, values in truth.items()}
            continuity = stats["maximum_relative_event_continuity_gap"]
            transversality = stats["minimum_normalized_event_transversality"]
        report["MP_event_references"] += 1
        report["MP_event_exponentials"] += count
        check(continuity <= 1e-13 and transversality > 0, "independent continuity and crossing direction")
        for key, actual in zip(FIELDS, derivative):
            check(
                all(
                    abs(exact(x) - y) <= mp.mpf("1e-16") + mp.mpf("1e-11") * abs(y) for x, y in zip(actual, truth[key])
                ),
                "independent forward derivative " + key,
            )
        weights = arrays(first["weights"])["weights"] * float(data["total"]) / 900
        work_weights = weights * data["N"]
        size = len(data["N"])
        for query in ("work", "mixed_moments"):
            if query == "work":
                cot = tuple(jnp.asarray(work_weights / 1e12 if key == "mean_kh" else np.zeros(size)) for key in FIELDS)
                scale, limit = mp.mpf("1e12"), mp.mpf(".01")
            else:
                cot = tuple(jnp.asarray(np.linspace(0.5 + i, 1.5 + i, size)) for i in range(len(FIELDS)))
                scale, limit = mp.mpf(1), None
            vjp = jax.jit(lambda xs, cs: jax.vjp(replay_at, xs)[1](cs)[0])
            gradient = tuple(map(np.asarray, vjp(args, cot)))
            report["native_VJP_products"] += 1
            check(all(np.all(np.isfinite(x)) for x in gradient), "finite complete reverse cotangents " + query)
            reverse = scale * sum(exact(a) * exact(e) for a, e in zip(gradient[6], data["energy"]))
            reference = scale * sum(
                exact(c) * y for key, cs in zip(FIELDS, cot) for c, y in zip(np.asarray(cs), truth[key])
            )
            if limit is None:
                limit = mp.mpf("1e-16") + mp.mpf("1e-11") * abs(reference)
            stage[query] = dict(reverse=float(reverse), independent=float(reference), error=float(reverse - reference))
            check(abs(reverse - reference) <= limit, "independent reverse derivative " + query)
        stage["certified"] = True
        save()
    check(
        report["native_JVP_products"] == 3
        and report["native_VJP_products"] == 6
        and report["primal_replays"] == 6
        and report["MP_event_references"] == 3
        and report["MP_event_exponentials"] <= 13
        and report["physical_roots"] == 0,
        "bounded crossing derivative comparison",
    )
    report.update(status="verified", stage="complete", bidirectional_reverse_verified=True)
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k: report.get(k) for k in ("status", "stage", "bidirectional_reverse_verified", "cases", "error")}))
if report["status"] != "verified":
    raise SystemExit(1)
