"""Resolve cheap finite differences before allocating the global transpose."""

from pathlib import Path
import gc
import hashlib
import json
import time
import numpy as np

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES

root = Path(__file__).parent
parent = root / "research-global-channel-corrected-probe.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "running" and prior["phase"] == "products"
assert all(row["passed"] for row in prior["checks"])
guard = root / "research-global-channel-corrected-probe-guard.json"
assert json.loads(guard.read_text())["status"] == "resource_stop"
output = root / "research-global-channel-products.json"
assert not output.exists()
started = time.perf_counter()
report = dict(status="running", phase="setup", config=prior["config"], checks=[], finite_differences=[],
              parent=dict(path=str(parent.resolve()), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
              producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
              provenance=collect(prior["config"],source_directory=root/(output.stem+"-sources")),
              scope="Staged one-step default global geometry JVP, three finite differences, then the transpose only if the finite-difference gates pass. Reuses the terminal parent's unchanged source/configuration primal checks; no full geometry case acceptance.")
assert report["provenance"]["source_sha256"] == prior["provenance"]["source_sha256"]


def save():
    report["seconds"] = time.perf_counter()-started
    write_result(output,report)


save()
try:
    ocean = ResearchOcean(report["config"], CASES["geometry_trajectory"])
    point = jnp.zeros(4)
    direction = jnp.asarray([1.,-2.,.5,3.])/jnp.sqrt(14.25)
    controlled = jax.jit(lambda z:ocean.controls(jnp.zeros(16).at[12:16].set(z)))

    def function(z):
        carry, parameters = controlled(z)
        return ocean.observe(ocean.prepared.step(carry,parameters=parameters)[0])

    report["phase"] = "jvp"
    save()
    value,tangent = jax.jvp(function,(point,),(direction,))
    np.testing.assert_allclose(value, prior["relaxed_observations"],rtol=1e-12,atol=1e-12)
    tangent = np.asarray(tangent)
    assert np.all(np.isfinite(tangent))
    report["tangent"] = tangent.tolist()
    report["primal_matches_parent"] = True
    report["phase"] = "finite_differences"
    save()
    matches = dict(heat=0,amoc=0,acc=0)
    for epsilon in (1e-4,1e-5,1e-6):
        difference = np.asarray((function(point+epsilon*direction)-function(point-epsilon*direction))/(2*epsilon))
        row = dict(epsilon=epsilon,scalars={})
        for name,index in (("heat",ocean.heat_index),("amoc",ocean.amoc_index),("acc",ocean.acc_index)):
            a,b = float(tangent[index]),float(difference[index])
            passed = bool(np.isclose(a,b,rtol=2e-3,atol=1e-8))
            matches[name]+=passed
            row["scalars"][name] = dict(tangent=a,difference=b,passed=passed)
        report["finite_differences"].append(row)
        save()
    for name,count in matches.items():
        report["checks"].append(dict(name="two scalar finite differences "+name,passed=count>=2,detail=count))
    if all(row["passed"] for row in report["checks"]):
        report["phase"] = "transpose"
        save()
        # The retained tangent is small; release its compiled graph before VJP.
        jax.clear_caches()
        gc.collect()
        seed = jnp.zeros_like(value).at[ocean.heat_index].set(1.).at[ocean.amoc_index].set(.2).at[ocean.acc_index].set(.1)
        transpose = jax.vjp(function,point)[1](seed)[0]
        left,right = float(np.asarray(seed)@tangent),float(transpose@direction)
        error = abs(left-right)/max(abs(left),abs(right),1.)
        report["checks"].append(dict(name="one-step geometry tangent transpose",passed=bool(np.isfinite(error) and error<1e-9),detail=dict(jvp=left,vjp=right,error=error)))
    report["status"] = "passed" if len(report["checks"])==4 and all(row["passed"] for row in report["checks"]) else "failed"
except Exception as error:
    report.update(status="error",error=dict(type=type(error).__name__,message=str(error)))
    save()
    raise
save()
print(dict(status=report["status"],seconds=report["seconds"],checks=report["checks"]))
