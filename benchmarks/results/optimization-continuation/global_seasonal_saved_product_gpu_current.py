"""Profile one native annual product from the preserved global warm state."""

from pathlib import Path
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
parent_path = root / "geometry-seasonal-current/result.json"
progress_path = root / "geometry-seasonal-current/progress.json"
parent, progress = [json.loads(path.read_text()) for path in (parent_path, progress_path)]
checkpoint = progress["engines"][0]["root_checkpoint"]
assert hashlib.sha256(Path(checkpoint["path"]).read_bytes()).hexdigest() == checkpoint["sha256"]
for name, digest in parent["provenance"]["source_sha256"].items():
    if name.startswith("veros/") or name.startswith("benchmarks/ad_demos/") and not name.endswith("/triage.py"):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
directory = root / "global-seasonal-saved-product-gpu-current"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from veros.ocean_response import OceanMap

started = time.perf_counter()
config = dict(parent["config"], device="gpu", artifact_directory=str(directory))
report = dict(
    status="running", config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in (parent_path, progress_path)],
    checkpoint=checkpoint, provenance=collect(config, source_directory=directory / "sources"),
    observations=[], restarts=[], completed_case=False,
    scope="One complete global annual native product at the saved CPU warm state, using the first "
    "Newton right-hand-side direction. Restore exact inputs, avoid four repeated forward years, "
    "and distinguish construction, native steps and final packing. This explicitly measures GPU "
    "execution; no root, spectrum, sensitivity solve or complete matrix case is accepted.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def stage(name):
    report["stage"] = name
    save()
    print(json.dumps(dict(stage=name, seconds=report["seconds"])), flush=True)


save()
try:
    ocean = ResearchOcean(config, CASES["geometry_seasonal"])
    _, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    model = OceanMap(ocean.prepared, parameters, ocean.observe, period_steps=360, phases=tuple(i / 12 for i in range(12)), ram_checkpoints=4)
    with np.load(checkpoint["path"]) as data:
        x, u, mapped = data["state"], data["inputs"], data["mapped"]
    input_size = sum(int(np.prod(leaf.shape)) for leaf, floating in zip(model.inputs.leaves, model.inputs.floating) if floating)
    assert x.size == model.state.size == 2332800 and u.size == input_size
    direction = mapped - x
    direction /= np.linalg.norm(direction)
    x, u, direction = [jax.device_put(value, jax.devices("gpu")[0]) for value in (x, u, direction)]
    model.activate("tangent")
    stage("construct_jvp")
    begin = time.perf_counter()
    (carry, parameters), (tangent, dp) = jax.jvp(model.construct, (x, u), (direction, jnp.zeros_like(u)))
    jax.block_until_ready((carry, parameters, tangent, dp))
    report["construct_seconds"] = time.perf_counter() - begin
    initial, initial_tangent = carry, tangent
    stage("native_annual_product")
    for step in range(1, 361):
        begin = time.perf_counter()
        carry, tangent = model.tangent_step(carry, parameters, tangent, dp)
        model.prepared.check_status(carry)
        jax.block_until_ready((carry, tangent))
        elapsed = time.perf_counter() - begin
        if step <= 5 or step % 30 == 0:
            arrays = [np.asarray(getattr(tangent.variables, name)) for name in ("temp", "salt", "u", "v", "tke", "eke")]
            report["observations"].append(dict(step=step, step_seconds=elapsed, finite=all(np.isfinite(value).all() for value in arrays), tangent_maximum=max(float(np.max(abs(value))) for value in arrays)))
            report["step"] = step
            save()
            print(json.dumps(report["observations"][-1]), flush=True)
        if step in (30, 120, 240, 360):
            path = directory / f"step-{step}.npz"
            arrays = {name: np.asarray(value) for name, value in carry.variables.items()}
            arrays.update({"tangent_" + name: np.asarray(value) for name, value in tangent.variables.items() if value.dtype != jax.dtypes.float0})
            np.savez_compressed(path, **arrays)
            report["restarts"].append(dict(step=step, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            save()
    stage("pack_product")
    value = model.pack_final(carry, initial)
    product = jax.jvp(model.pack_final, (carry, initial), (tangent, initial_tangent))[1]
    value, product = np.asarray(value), np.asarray(product)
    report.update(status="measured", product_finite=bool(np.isfinite(product).all()), product_maximum=float(np.max(abs(product))), cpu_gpu_map_relative_difference=float(np.linalg.norm(value - mapped) / max(np.linalg.norm(mapped), 1e-30)), phase="complete")
    np.savez_compressed(directory / "product.npz", value=value, product=product, direction=np.asarray(direction))
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
