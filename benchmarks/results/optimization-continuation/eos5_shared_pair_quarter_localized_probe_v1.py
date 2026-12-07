"""Test two retained four-phase roots with independent crossing localization."""
from functools import partial
from pathlib import Path
from types import FunctionType
import hashlib
import json
import traceback

import numpy as np
from scipy.integrate import solve_ivp

B = Path(__file__).resolve().parent
stem = "eos5-shared-pair-quarter-localized-probe-v1"
sp = B / (stem + "-specification.json")
OUT = B / (stem + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(sp.read_text())
result = dict(status="running", native_roots=0, ODEs=0, observations={})


def ref(p):
    p = Path(p)
    with p.open("rb") as f:
        return dict(path=str(p), sha256=hashlib.file_digest(f, "sha256").hexdigest())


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
    from eos5_preceding_shear_ode_v1 import integrate as baseline_ode
    from eos5_crossing_aware_ode_v1 import integrate as localized_ode

    for key, bundle in SPEC["roots"].items():
        host = arrays(bundle["inputs"])
        out = arrays(bundle["root"])
        trace = arrays(bundle["trace"])
        n_phase = len(host["source_schedule"])
        assert n_phase == 4
        result["observations"][key] = all_ode = {}
        base = (
            baseline_ode
            if key == "0.0"
            else FunctionType(
                baseline_ode.__code__,
                dict(baseline_ode.__globals__, solve_ivp=partial(solve_ivp, max_step=1 / 256)),
                argdefs=baseline_ode.__defaults__,
                closure=baseline_ode.__closure__,
            )
        )
        for name, source, method in (
            ("retained", base, "DOP853"),
            ("localized_DOP853", localized_ode, "DOP853"),
            ("localized_RK45", localized_ode, "RK45"),
        ):
            energy = host["energy"]
            phases = []
            for phase, rate in enumerate(host["source_schedule"]):
                local = dict(
                    host,
                    energy=energy,
                    dt_mom=host["dt_mom"] / n_phase,
                    dt_tracer=host["dt_tracer"] / n_phase,
                    eke_rate=rate,
                )
                states = dict(out, fraction=out["phase_fractions"][phase])
                values, stats = source(local, states, method, 6000, lagged_shear=host["preceding_shear"])
                result["ODEs"] += 1
                prefix = f"phase{phase}_"
                scores = {
                    f: float(np.max(abs(v - trace[prefix + f]) / (1e-16 + 1e-11 * abs(v)))) for f, v in values.items()
                }
                row = dict(maximum_tolerance_factor=max(scores.values()), fields=scores, **stats)
                phases.append(row)
                if "independent_crossings" in stats:
                    count = int(trace[prefix + "segment_count"])
                    native = np.cumsum(trace[prefix + "segment_dt"][: count - 1]) / float(local["dt_mom"])
                    actual = stats["independent_crossings"]
                    assert len(native) == len(actual), (key, phase, method, native, actual)
                    assert np.allclose(native, actual, rtol=0, atol=1e-7), (key, phase, method, native, actual)
                energy = values["end"]
            all_ode[name] = dict(phases=phases, passed=all(p["maximum_tolerance_factor"] <= 1 for p in phases))
        assert not all_ode["retained"]["passed"]
        assert all_ode["localized_DOP853"]["passed"] and all_ode["localized_RK45"]["passed"]
    assert result["ODEs"] == 24
    result.update(
        status="verified",
        crossing_aware_independent_check_verified=True,
        scope="Both retained failure cases. Independent crossing discovery and moment integration. Original accuracy and total RHS cap.",
    )
except Exception:
    result.update(status="failed", error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__), specification=ref(sp))
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({k: result.get(k) for k in ("status", "crossing_aware_independent_check_verified", "error")}))
if result["status"] != "verified":
    raise SystemExit(1)
