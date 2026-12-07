"""Measure overlap and resident memory of independent geometry callbacks."""
from pathlib import Path
import hashlib
import json
import threading
import time
import numpy as np
import psutil
from benchmarks.ad_demos.baseline import configure
configure("cpu")
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.geometry_response import FiniteGeometryError
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
root = Path(__file__).parent
output = root / "geometry-grid-trial-admissibility.json"
assert not output.exists()
parent = root / "geometry-local-phase-release-current/result.json"
prior = json.loads(parent.read_text())
config = prior["config"]
started = time.perf_counter()
report = dict(status="running", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent.resolve()), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    config=config, provenance=collect(config, source_directory=root / "geometry-grid-trial-admissibility-sources"), events=[], peak_active_callbacks=0,
    scope="Native control construction only, without ocean advances or refined models. Check whether the failed grid trial violates the original minimum wet-cell fraction; retain all native status codes and vertical coordinates.")
process = psutil.Process()
def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)
save()
try:
    ocean = ResearchOcean(config, CASES["geometry_local"])
    fit = jnp.asarray(prior["metrics"]["fitted"])
    point = float(fit[2])
    report["trials"] = []
    for step in (0.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001):
        z = point - step
        full = jnp.zeros(16).at[jnp.asarray([12, 13, 14, 15])].set(fit.at[2].set(z))
        carry, parameters = ocean.controls(full)
        jax.block_until_ready(carry)
        vs = carry.variables
        depth = 100 * jnp.exp(0.5 * fit[3])
        count = jnp.sum(depth > -vs.zw)
        bottom = jnp.clip(ocean.nz - count, 0, ocean.nz - 1)
        fraction = (depth + vs.zw[bottom]) / vs.dzt[bottom]
        row = dict(step=step, coordinate=z, failure_code=int(carry.failure_code), failed_iteration=int(carry.failed_iteration), opening_m=float(depth), selected_layers=int(count), bottom_fraction=float(fraction), minimum_fraction=0.1, dzt=np.asarray(vs.dzt), zw=np.asarray(vs.zw))
        report["trials"].append(row)
        save()
    report["native_trial_rejection_confirmed"] = report["trials"][2]["failure_code"] == 6 and report["trials"][2]["bottom_fraction"] < 0.1
    assert report["native_trial_rejection_confirmed"]
    report["status"] = "measured"
except Exception as error:
    import traceback
    report.update(status="error", error=dict(type=type(error).__name__, message=str(error)), traceback=traceback.format_exc())
    save()
    raise
save()
print(report["status"], report["native_trial_rejection_confirmed"], report["seconds"])
