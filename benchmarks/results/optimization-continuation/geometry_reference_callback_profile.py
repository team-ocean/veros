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
output = root / "geometry-reference-callback-profile.json"
assert not output.exists()
parent = root / "geometry-local-phase-release-current/result.json"
prior = json.loads(parent.read_text())
config = prior["config"]
started = time.perf_counter()
report = dict(status="running", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent.resolve()), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    config=config, provenance=collect(config, source_directory=root / "geometry-reference-callback-profile-sources"), events=[], peak_active_callbacks=0,
    scope="Ordinary paired forwards at the saved fitted grid coordinate. Callback overlap and resident memory are measured without changing native evaluation. No derivative, fit or complete case acceptance is inferred.")
lock = threading.Lock()
active = 0
process = psutil.Process()
def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)
original = FiniteGeometryError.evaluate
def measured(self, inputs):
    global active
    event = dict(input_sha256=hashlib.sha256(np.asarray(inputs).tobytes()).hexdigest(), thread=threading.get_ident())
    with lock:
        active += 1
        report["peak_active_callbacks"] = max(active, report["peak_active_callbacks"])
        event.update(start=time.perf_counter() - started, active_at_start=active, start_rss_mib=process.memory_info().rss / 2**20)
        report["events"].append(event)
        save()
    try:
        return original(self, inputs)
    finally:
        with lock:
            event.update(end=time.perf_counter() - started, end_rss_mib=process.memory_info().rss / 2**20)
            active -= 1
            save()
FiniteGeometryError.evaluate = measured
save()
try:
    ocean = ResearchOcean(config, CASES["geometry_local"])
    fit = jnp.asarray(prior["metrics"]["fitted"])
    def error(z):
        full = jnp.zeros(16).at[jnp.asarray([12,13,14,15])].set(fit.at[2].set(z))
        carry, parameters = ocean.controls(full)
        return ocean.prepared.grid_reference_error(carry, parameters=parameters, refinement=2, response="local", steps=1)["error"]
    point = float(fit[2])
    canonical = float(error(point))
    assert np.isclose(canonical, prior["metrics"]["gradient_audits"][-1]["value"], rtol=1e-12, atol=1e-12)
    report["canonical"] = canonical
    for epsilon in (1e-4, 3e-5):
        plus, minus = error(point + epsilon), error(point - epsilon)
        jax.block_until_ready((plus, minus))
        report.setdefault("pairs", []).append(dict(epsilon=epsilon, plus=float(plus), minus=float(minus)))
        save()
    report["status"] = "measured"
except Exception as error:
    import traceback
    report.update(status="error", error=dict(type=type(error).__name__, message=str(error)), traceback=traceback.format_exc())
    save()
    raise
save()
print(report["status"], report["peak_active_callbacks"], report["seconds"])
