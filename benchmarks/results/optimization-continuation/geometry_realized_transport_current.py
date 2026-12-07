"""Recheck discrete transport at the saved fitted controls on valid native carries."""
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
from benchmarks.ad_demos.responses import Response

root = Path(__file__).parent
output = root / "geometry-realized-transport-current.json"
assert not output.exists()
started = time.perf_counter()
def reference(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
parent = root / "geometry-local-deferred/result.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "error" and "Taylor remainder" in prior["error"]
config = prior["config"]
report = dict(status="running", phase="setup", config=config, producer=reference(Path(__file__)),
    parent=reference(parent), provenance=collect(config, source_directory=root / (output.stem + "-sources")),
    native_realizations=[],
    scope="Fresh relaxed/discrete local transports at saved inverse controls after integer-layer realization and centered production density changes. Each realized carry must complete its native step with zero failure code. Original 10% transport criterion remains. No inverse, grid optimization or complete geometry acceptance is inferred.")
def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)
save()
try:
    ocean = ResearchOcean(config, CASES["geometry_local"])
    response = Response(ocean, (12, 13, 14, 15), config)
    fit = jnp.asarray(prior["metrics"]["fitted"])
    before = int(ocean.initial.variables.itt)
    original = ocean.advance
    def recorded(*args, **kwargs):
        carry = original(*args, **kwargs)
        row = dict(phase_days=kwargs["phase_days"], iteration=int(carry.variables.itt), failure_code=int(carry.failure_code))
        report["native_realizations"].append(row)
        assert row["iteration"] == before + 1 and row["failure_code"] == 0
        save()
        return carry
    ocean.advance = recorded
    relaxed = np.asarray(response.values(fit))
    report["phase"] = "realized_steps"
    save()
    realized = np.asarray(response.values(fit, realized=True))
    a, b = relaxed[..., ocean.acc_index:], realized[..., ocean.acc_index:]
    passed = bool(np.isfinite(a).all() and np.isfinite(b).all() and np.allclose(b, a, rtol=0.1, atol=1e-3))
    target = root / "geometry-realized-transport-current-values.npz"
    np.savez_compressed(target, controls=np.asarray(fit), relaxed=relaxed, realized=realized)
    report.update(status="measured", phase="complete", realized_transport_passed=passed,
        relaxed_transport=a.tolist(), realized_transport=b.tolist(), rtol=0.1, atol=1e-3, snapshot=reference(target))
except Exception as error:
    import traceback
    report.update(status="error", error=dict(type=type(error).__name__, message=str(error)), traceback=traceback.format_exc())
    save()
    raise
save()
print({k: report[k] for k in ("status", "realized_transport_passed", "seconds")})
