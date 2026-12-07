"""Distinguish the failed first four-phase check from a physical root error."""

from functools import partial
from pathlib import Path
from types import FunctionType
import hashlib
import json
import sys
import traceback

import numpy as np
from scipy.integrate import solve_ivp

B = Path(__file__).resolve().parent
stem = "eos5-shared-pair-quarter-shape-ode-probe-v1"
spec_path = B / (stem + "-specification.json")
OUT = B / (stem + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(spec_path.read_text())
result = dict(status="running", native_roots=0, observations={})


def ref(path):
    path = Path(path)
    with path.open("rb") as f:
        return dict(path=str(path), sha256=hashlib.file_digest(f, "sha256").hexdigest())


def checked(v):
    assert ref(v["path"]) == v, v["path"]
    return Path(v["path"])


def arrays(v):
    with np.load(checked(v), allow_pickle=False) as z:
        return dict(z)


try:
    checked(SPEC["producer"])
    for item in SPEC["sources"]:
        checked(item)
    sys.path.insert(0, SPEC["mpmath_path"])
    import mpmath as mp
    from eos5_preceding_shear_ode_v1 import integrate
    from eos5_preceding_shear_reference_v2 import reference_mapping

    mp.mp.dps = 80
    failure = json.loads(checked(SPEC["failure"]).read_text())
    assert failure["full_law_ODEs"] == 1 and not failure["checks"][-1]["passed"]
    assert failure["checks"][-1]["name"] == "original independent physical ODE DOP853"
    host = arrays(SPEC["inputs"])
    out = arrays(SPEC["root"])
    trace = arrays(SPEC["trace"])
    source = host["source_schedule"][0]
    local = dict(host, dt_mom=host["dt_mom"] / 4, dt_tracer=host["dt_tracer"] / 4, eke_rate=source)
    state = dict(out, fraction=out["phase_fractions"][0])
    phase = {key.removeprefix("phase0_"): value for key, value in trace.items() if key.startswith("phase0_")}
    count = int(phase["segment_count"])
    proof = {key: state[key] for key in ("N", "M", "Q", "fraction")}
    proof.update({key: phase[key] for key in ("end", "mean", "mean_mu", "mean_kh", "heat")})
    proof.update(
        segment_dt=phase["segment_dt"][:count],
        segment_probe=(phase["energy_path"][:count] + phase["energy_path"][1 : count + 1]) / 2,
        segment_event_threshold=phase["segment_event_threshold"][:count],
    )
    settings = json.loads(checked(SPEC["settings"]).read_text())["response_settings"]
    settings = dict(settings, dt_tracer=float(local["dt_tracer"]))
    _, moments, mapping, events = reference_mapping(
        proof,
        host["energy"].astype(np.longdouble),
        dict(lagged_shear=host["preceding_shear"], eke_rate=source),
        settings,
        host["bg"],
        float(local["dt_mom"]),
    )
    result["independent_events"] = dict(count=count, moments=moments, mapping=mapping, gap=events)
    assert all(x["passed"] for x in moments) and max(mapping) <= 1e-13 and events <= 1e-13

    for method, max_step in (("DOP853", None), ("DOP853", 1 / 128), ("DOP853", 1 / 256), ("RK45", 1 / 256)):
        ode = (
            integrate
            if max_step is None
            else FunctionType(
                integrate.__code__,
                dict(integrate.__globals__, solve_ivp=partial(solve_ivp, max_step=max_step)),
                argdefs=integrate.__defaults__,
                closure=integrate.__closure__,
            )
        )
        values, stats = ode(local, state, method, 6000, lagged_shear=host["preceding_shear"])
        scaled = {key: float(np.max(abs(v - phase[key]) / (1e-16 + 1e-11 * abs(v)))) for key, v in values.items()}
        result["observations"][str((method, max_step))] = dict(
            original_tolerance_factor=scaled,
            passed=max(scaled.values()) <= 1.0,
            **stats,
        )
    accepted = [o["passed"] for o in result["observations"].values()]
    assert accepted == [False, True, True, True], accepted
    result.update(status="verified", bounded_DOP853_verified=True, scope="First saved four-phase root and phase only.")
except Exception:
    result.update(status="failed", error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__), specification=ref(spec_path))
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({k: result.get(k) for k in ("status", "bounded_DOP853_verified", "error")}))
if result["status"] != "verified":
    raise SystemExit(1)
