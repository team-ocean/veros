"""Compare two causal half steps against saved physical full steps."""
import os

os.environ["JAX_PLATFORMS"] = "cpu"
from pathlib import Path
import json, hashlib, time as clock, traceback, sys, ast
import numpy as np

B = Path(__file__).resolve().parent
SP = B / "eos5-unclamped-time-crossing-v1-specification.json"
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

OUT = B / "eos5-unclamped-time-crossing-v1-cpu"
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


from eos5_jax_floored_bidir_events_v1 import integrate as bidirectional

try:
    checked(SPEC["producer"])
    for dep in SPEC["sources"]:
        checked(dep)
    parent = load(SPEC["parent"])
    check(parent["current_model"] == "current_viscosity" and parent["current_half"] == 2,
          "frozen second half-step trial")
    rejected = arrays(parent["initial_event"])
    check(int(rejected["status"]) == 2, "downward-only interval certificate failed")
    host = arrays(parent["inputs"])
    out = arrays(parent["initial_conditional"])
    args = [out[k] for k in ("N", "Q", "M")] + [host["bg"], out["fraction"],
            host["dt_tracer"] / host["dt_mom"]] + [host[k] for k in (
                "energy", "previous", "h", "eke_rate", "dt_mom", "ck", "ce", "mxl_min", "mu_floor", "mu_max")]
    event = host_tree(jax.jit(bidirectional)(*(jnp.asarray(x) for x in args)))
    report["native_conditionals"] = 1
    report["events"] = snapshot("event-trace", event)
    check(int(event["status"]) == 0 and bool(event["continuous_branch_certified"]),
          "two-direction interval certificate")
    count = int(event["segment_count"])
    surface = event["segment_event_threshold"][:count]
    upward = (surface > 0) & (event["energy_path"][:count] < surface * (1 - 1e-13))
    report["upward_events"] = np.argwhere(upward).tolist()
    check(np.any(upward), "crosses a mixing threshold upward")
    out.update({key: event[key] for key in ("end", "mean", "mean_mu", "mean_kh", "heat")})
    report["moments"] = snapshot("corrected-conditional", out)
    historical = load(SPEC["historical_parent"])
    settings = dict(historical["response_settings"], dt_mom=450., dt_tracer=21600.)
    v = {key: out[key] for key in ("N", "Q", "M", "fraction", "end", "mean", "mean_mu", "mean_kh", "heat")}
    v.update(segment_dt=event["segment_dt"][:count],
             segment_probe=(event["energy_path"][:count] + event["energy_path"][1:count+1]) / 2,
             segment_event_threshold=surface)
    data = dict(previous_source=host["previous"], eke_rate=host["eke_rate"])
    reference, comparisons, relative, event_gap = current_reference(v,host["energy"],data,settings,host["bg"],450.)
    report.update(MP_event_references=1, MP_event_exponentials=count,
                  event_gap=event_gap, relative_mapping_error=max(relative), independent_moments=comparisons,
                  independent_reference=snapshot("80-digit-moments", reference))
    check(all(c["passed"] for c in comparisons) and max(relative) <= 1e-13 and event_gap <= 1e-13,
          "original independent moments, mapping and event precision")
    report["independent_ODEs"] = []
    for method in ("DOP853", "RK45"):
        values, stats = full_law_ode(host,out,method,6000)
        report["full_law_ODEs"] += 1
        for key, true in values.items():
            difference = np.abs(out[key].astype(L) - true.astype(L))
            check(np.all(difference <= L("1e-16") + L("1e-11") * np.abs(true.astype(L))),
                  f"full-law {method}/{key}")
        report["independent_ODEs"].append(dict(**stats, fields=snapshot(method, values)))
    report.update(status="verified", stage="complete", bidirectional_frozen_trial_verified=True)
except Exception:
    report.update(status="failed", error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__), specification=ref(SP))
    save()
print(json.dumps({k:report.get(k) for k in ("status","upward_events","event_gap","relative_mapping_error","error")}))
if report["status"] != "verified":
    raise SystemExit(1)
