"""Resolve fitted-point Taylor behavior using saved derivatives and fresh forwards."""

from pathlib import Path
import hashlib
import json
import time

import numpy as np

from benchmarks.ad_demos.baseline import configure

configure("cpu")

import jax.numpy as jnp

from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean

root = Path(__file__).parent
output = root / "global-geometry-fitted-taylor.json"
assert not output.exists()
started = time.perf_counter()


def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


parent = root / "geometry-local-deferred/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "error" and "Taylor remainder" in prior["error"]
original = prior["metrics"]["gradient_audits"][-1]
report = dict(
    status="running",
    phase="setup",
    config=prior["config"],
    parent=reference(parent),
    producer=reference(Path(__file__)),
    provenance=collect(prior["config"], source_directory=root / (output.stem + "-sources")),
    samples=[],
    new_derivative_products=0,
    scope="Fresh smaller-scale forwards at the saved fitted local grid objective. Reuse of its complete "
    "control gradient requires identical physical sources and canonical primal. Original FD tolerances and "
    "Taylor-order criteria remain; no inverse fit is repeated and no complete geometry case is accepted.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    required = [name for name in report["provenance"]["source_sha256"] if name.startswith("veros/")]
    required += [
        "benchmarks/ad_demos/" + name + ".py"
        for name in (
            "geometry_reference",
            "geometry_response",
            "grid_reference",
            "research_ocean",
            "finite_response",
            "research",
        )
    ]
    assert all(
        report["provenance"]["source_sha256"][name] == prior["provenance"]["source_sha256"][name] for name in required
    )
    report["unchanged_sources"] = required
    ocean = ResearchOcean(report["config"], CASES["geometry_local"])
    fit = jnp.asarray(prior["metrics"]["fitted"])

    def function(z):
        controls = jnp.zeros(16).at[jnp.asarray([12, 13, 14, 15])].set(fit.at[2].set(z))
        carry, parameters = ocean.controls(controls)
        return float(
            ocean.prepared.grid_reference_error(carry, parameters=parameters, refinement=2, response="local", steps=1)[
                "error"
            ]
        )

    point = float(fit[2])
    value = function(point)
    assert np.isclose(value, original["value"], rtol=1e-12, atol=1e-12)
    derivative = original["derivative"]
    report.update(value=value, derivative=derivative, phase="fresh_forwards")
    for sample in original["samples"]:
        report["samples"].append(
            dict(epsilon=sample["epsilon"], plus=sample["plus"], minus=sample["minus"], reused=True)
        )
    save()
    for epsilon in (3e-5, 1e-5, 3e-6, 1e-6):
        plus, minus = function(point + epsilon), function(point - epsilon)
        report["samples"].append(dict(epsilon=epsilon, plus=plus, minus=minus, reused=False))
        save()
    for sample in report["samples"]:
        sample["difference"] = (sample["plus"] - sample["minus"]) / (2 * sample["epsilon"])
        sample["matched"] = bool(np.isclose(sample["difference"], derivative, rtol=2e-3, atol=1e-8))
        sample["remainder"] = abs(sample["plus"] - value - sample["epsilon"] * derivative)
    orders = [
        (
            float(np.log(a["remainder"] / b["remainder"]) / np.log(a["epsilon"] / b["epsilon"]))
            if a["remainder"] > 1e-13 and b["remainder"] > 1e-13
            else None
        )
        for a, b in zip(report["samples"][:-1], report["samples"][1:])
    ]
    plateau = sum(sample["matched"] for sample in report["samples"]) >= 2
    taylor = any(order is not None and 1.7 < order < 2.3 for order in orders)
    taylor |= max(sample["remainder"] for sample in report["samples"]) <= 1e-9 * max(1, abs(value))
    report.update(
        status="passed" if plateau and taylor else "failed",
        phase="complete",
        orders=orders,
        plateau=plateau,
        taylor=taylor,
    )
except Exception as error:
    import traceback

    report.update(
        status="error", error=dict(type=type(error).__name__, message=str(error)), traceback=traceback.format_exc()
    )
    save()
    raise
save()
print({key: report.get(key) for key in ("status", "seconds", "plateau", "taylor", "orders")})
