"""Audit a native one-day product at the saved unresolved global Newton state."""

from pathlib import Path
import hashlib
import json
import os
import time
import traceback

os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros.adjustment import ImplicitResponse
from veros.ocean_response import OceanMap

root = Path(__file__).resolve().parent
paths = [root / name for name in ("geometry-equilibrium-gpu-current/result.json", "geometry-equilibrium-gpu-current/progress.json", "global-seasonal-residual-fields.json")]
preparation, progress, partition = [json.loads(path.read_text()) for path in paths]
for name, digest in preparation["provenance"]["source_sha256"].items():
    if (name.startswith("veros/") and name != "veros/checkpointing.py") or name.startswith("benchmarks/ad_demos/") and not name.endswith("/triage.py"):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
checkpoint = progress["engines"][0]["latest_linear_state"]
restart = dict(packed_state=checkpoint)
directory = root / "global-equilibrium-saved-product-audit-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
config = dict(preparation["config"], artifact_directory=str(directory))
report = dict(status="running", config=config, producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths], provenance=collect(config, source_directory=directory / "sources"), period_steps=1, restart=restart["packed_state"], samples=[], completed_native_maps=0, completed_case=False, scope="Current native one-day state JVP at the latest preserved unresolved global Newton state. Use the normalized root residual and three paired finite differences with the existing full-field tolerance. The changed checkpoint-transfer module is unused and its constructor is replaced by a hard failure. Preserve every field. This does not accept a root, linear solve, spectrum, sensitivity or matrix case.")


def save():
    report["seconds"] = time.perf_counter()-started
    write_result(output, report)


def reject(*args, **kwargs):
    raise AssertionError("Native map-product audit must not construct an implicit response")


import veros.checkpointing as checkpointing
checkpointing.CheckpointStore.__init__ = reject
ImplicitResponse.__init__ = reject
save()
try:
    ocean = ResearchOcean(config, CASES["geometry_equilibrium"])
    _, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    model = OceanMap(ocean.prepared, parameters, ocean.observe, period_steps=1, phases=(), ram_checkpoints=4)
    for record in (checkpoint,):
        assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
    with np.load(restart["packed_state"]["path"]) as archive:
        state = archive["state"]
    with np.load(checkpoint["path"]) as archive:
        inputs = archive["inputs"]
    assert state.size == model.state.size == 2332800 and np.isfinite(state).all()
    report["phase"] = "baseline_native_map"
    save()
    value = np.asarray(model.mapping(state, inputs))
    report["completed_native_maps"] += 1
    assert np.isfinite(value).all()
    direction = value-state
    report["root_residual"] = float(np.max(abs(direction)))
    direction /= np.linalg.norm(direction)
    report["phase"] = "native_one_day_product"
    save()
    product = np.asarray(model.product(state, inputs, direction, np.zeros_like(inputs)))
    report["completed_native_maps"] += 1
    path = directory / "native-product.npz"
    np.savez_compressed(path, state=state, inputs=inputs, value=value, direction=direction, product=product)
    report["native_product"] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    report["product_finite"] = bool(np.isfinite(product).all())
    save()
    assert report["product_finite"], "Native one-day product is nonfinite"
    model.activate("forward")
    for epsilon in (1e-3, 1e-4, 1e-5):
        report["phase"] = f"paired_one_day_maps_{epsilon}"
        save()
        plus = np.asarray(model.mapping(state+epsilon*direction, inputs))
        report["completed_native_maps"] += 1
        minus = np.asarray(model.mapping(state-epsilon*direction, inputs))
        report["completed_native_maps"] += 1
        secant = (plus-minus)/(2*epsilon)
        row = dict(epsilon=epsilon, fields=[])
        path = directory / f"paired-endpoints-{epsilon}.npz"
        np.savez_compressed(path, plus=plus, minus=minus)
        row["packed_endpoints"] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        offset = 0
        for field in partition["fields"]:
            count = field["coordinates"]
            expected = product[offset:offset+count]
            actual = secant[offset:offset+count]
            error, norm = float(np.linalg.norm(actual-expected)), float(np.linalg.norm(expected))
            row["fields"].append(dict(field=field["field"], tangent_norm=norm, secant_norm=float(np.linalg.norm(actual)), error=error, relative_error=error/max(norm, float(np.linalg.norm(actual)), 1e-30), passed=bool(np.isfinite(actual).all() and error <= 2e-3*norm+1e-8)))
            offset += count
        assert offset == state.size
        row["all_fields_passed"] = all(field["passed"] for field in row["fields"])
        report["samples"].append(row)
        save()
    report.update(status="measured", phase="complete", matching_scales=sum(row["all_fields_passed"] for row in report["samples"]))
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
