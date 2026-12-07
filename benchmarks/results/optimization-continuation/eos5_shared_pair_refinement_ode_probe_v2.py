"""Resolve the first smaller-time independent ODE discrepancy without a new root."""
from functools import partial
from pathlib import Path
from types import FunctionType
import hashlib
import json
import traceback

import numpy as np
from scipy.integrate import solve_ivp

B = Path(__file__).resolve().parent
stem = "eos5-shared-pair-refinement-ode-probe-v2"
sp = B / (stem + "-specification.json")
OUT = B / (stem + "-cpu")
OUT.mkdir(exist_ok=False)
SPEC = json.loads(sp.read_text())
result = dict(status="running", roots=0, momentum_stages=0, ODEs={})


def ref(p):
    p = Path(p)
    with p.open("rb") as f:
        return dict(path=str(p), sha256=hashlib.file_digest(f, "sha256").hexdigest())


def checked(v):
    assert ref(v["path"]) == v, v["path"]
    return Path(v["path"])


def load(v):
    return json.loads(checked(v).read_text())


try:
    checked(SPEC["producer"])
    for v in SPEC["sources"]:
        checked(v)
    from eos5_preceding_shear_ode_v1 import integrate

    failure = load(SPEC["failure"])
    assert failure["status"] == "failed" and failure["refined_interval"] == 1 and failure["beta"] == 0
    assert failure["checks"][-1]["name"] == "original independent physical ODE RK45"
    config = load(SPEC["historical_parent"])["response_settings"]
    with np.load(checked(SPEC["archive"])) as z:
        x, y = 30, 5
        k = int(z["kbot"][x, y]) - 1
        dt, tr = 225.0, 10800.0
        zw = z["zw"][k:]
        bg = np.maximum(config["kappaH_min"], (0.8 + 1.05 / config["pi"] * np.arctan((-zw - 2500.0) / 222.2)) * 1e-4)
        bg[-1] = 0
        host = dict(
            h=z["dzt"][k:],
            energy=z["tke"][x, y, k:, int(z["tau"])],
            bg=bg,
            dt_mom=dt,
            dt_tracer=tr,
            ce=config["c_eps"],
            ck=config["c_k"],
            mxl_min=config["mxl_min"],
            mu_floor=config["kappaM_min"],
            mu_max=config["kappaM_max"],
        )
    with np.load(checked(load(SPEC["prior_shear"])["handoff"])) as z:
        shear = z["preceding_shear_squared"][x - 2, y - 2, k:]
    with np.load(checked(SPEC["root"])) as z:
        out = dict(z)
    with np.load(checked(SPEC["trace"])) as z:
        trace = dict(z)
    assert np.array_equal(out["incoming_energy"], host["energy"])
    host["eke_rate"] = out["source0"]
    for label, method, step in (
        ("DOP853", "DOP853", None),
        ("RK45", "RK45", None),
        ("RK45_bounded", "RK45", 1 / 128),
        ("RK45_confirmation", "RK45", 1 / 256),
    ):
        ode = (
            integrate
            if step is None
            else FunctionType(
                integrate.__code__,
                dict(integrate.__globals__, solve_ivp=partial(solve_ivp, max_step=step)),
                argdefs=integrate.__defaults__,
                closure=integrate.__closure__,
            )
        )
        values, stats = ode(host, out, method, 6000, lagged_shear=shear)
        scores = {key: float(np.max(abs(trace[key] - v) / (1e-16 + 1e-11 * abs(v)))) for key, v in values.items()}
        result["ODEs"][label] = dict(
            guard_max_step=step, ratios_to_original_bound=scores, passed=max(scores.values()) <= 1.0, **stats
        )
    assert not result["ODEs"]["RK45"]["passed"]
    assert all(result["ODEs"][k]["passed"] for k in ("DOP853", "RK45_bounded", "RK45_confirmation"))
    result.update(
        status="verified",
        bounded_independent_RK45_verified=True,
        scope="Only the saved first failing fine predictor root. Original tolerances and RHS cap remain fixed. The independent RK45 check converges with a predeclared maximum normalized step.",
    )
except Exception:
    result.update(status="failed", error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__), specification=ref(sp))
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({k: result.get(k) for k in ("status", "bounded_independent_RK45_verified", "error")}))
if result["status"] != "verified":
    raise SystemExit(1)
