"""Measure longer same-phase forward preparation before annual implicit solves."""

from pathlib import Path
import ast
import hashlib
import json
import os
import time
import zipfile

root = Path(__file__).resolve().parent
paths = [root / name for name in ("global-seasonal-saved-product-gpu-current/result.json", "global-seasonal-residual-fields.json")]
parent, partition = [json.loads(path.read_text()) for path in paths]
assert parent["status"] == partition["status"] == "measured"
for name, digest in parent["provenance"]["source_sha256"].items():
    if (name.startswith("veros/") and name not in ("veros/adjustment.py", "veros/ocean_response.py")) or name.startswith("benchmarks/ad_demos/") and not name.endswith("/triage.py"):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
with zipfile.ZipFile(parent["provenance"]["source_snapshot"]) as archive:
    previous = ast.parse(archive.read("veros/ocean_response.py"))
current = ast.parse(Path("veros/ocean_response.py").read_text())
for module in (previous, current):
    module.body = [node for node in module.body if not isinstance(node, ast.FunctionDef) or node.name != "response"]
    for cls in (node for node in module.body if isinstance(node, ast.ClassDef)):
        omitted = {"PrognosticCoordinates": "active_mask", "OceanMap": "active_state_mask"}.get(cls.name)
        cls.body = [node for node in cls.body if not isinstance(node, ast.FunctionDef) or node.name != omitted]
assert ast.dump(previous, include_attributes=False) == ast.dump(current, include_attributes=False)
directory = root / "global-seasonal-forward-preparation-gpu"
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
from veros.adjustment import ImplicitResponse
from veros.ocean_response import OceanMap


def reject(*args, **kwargs):
    raise AssertionError("Forward preparation must not run an implicit solve or derivative")


ImplicitResponse.__init__ = reject
started = time.perf_counter()
config = dict(parent["config"], artifact_directory=str(directory))
report = dict(status="running", config=config, producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths], provenance=collect(config, source_directory=directory / "sources"), years=[], starting_completed_years=5, maximum_completed_years=20, root_tolerance=1e-9, root_residual_threshold=1e-10, new_ocean_steps=0, completed_case=False, scope="Fifteen additional ordinary native annual maps from the preserved fifth-year GPU endpoint. Retain original physical inputs, one-year phase reset, gauge and full-state residual criterion. No root solver, AD, stability spectrum, estimator validation or matrix case is accepted.")


def save():
    report["seconds"] = time.perf_counter()-started
    write_result(output, report)


save()
ocean = ResearchOcean(config, CASES["geometry_seasonal"])
_, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
model = OceanMap(ocean.prepared, parameters, ocean.observe, period_steps=360, phases=tuple(i/12 for i in range(12)), ram_checkpoints=4)
model.product = model.transpose = model.observation_product = model.observation_transpose = reject
assert not model.compiled_cycles
native_step = model.prepared._compiled_step
observe = jax.jit(ocean.observe)
phase_observations = []
year_step = 0


def observed_step(carry, parameters, step_inputs):
    global year_step
    if year_step % 30 == 0:
        values = np.asarray(observe(carry))
        assert np.isfinite(values).all()
        phase_observations.append(dict(day=year_step, values=values.tolist()))
    result = native_step(carry, parameters, step_inputs)
    year_step += 1
    return result


model.prepared._compiled_step = observed_step
report["observation_indices"] = dict(heat=ocean.heat_index, amoc=ocean.amoc_index)
report["observation_scales"] = np.asarray(ocean.observation_scales).tolist()
report["observation_scope"] = "Twelve normalized native phase observations sampled from existing carries before steps 1, 31, ..., 331. The wrapper returns the exact original compiled-step result and adds no ocean steps. Annual samples do not establish an invariant distribution."
checkpoint = parent["checkpoint"]
assert hashlib.sha256(Path(checkpoint["path"]).read_bytes()).hexdigest() == checkpoint["sha256"]
product_path = directory.parent / "global-seasonal-saved-product-gpu-current/product.npz"
report["starting_endpoint"] = dict(path=str(product_path), sha256=hashlib.sha256(product_path.read_bytes()).hexdigest())
with np.load(checkpoint["path"]) as archive:
    inputs = archive["inputs"]
with np.load(product_path) as archive:
    state = archive["value"]
assert state.size == model.state.size == 2332800
with jax.default_device(jax.devices("gpu")[0]):
    for year in range(6, 21):
        year_step = 0
        phase_observations.clear()
        begin = time.perf_counter()
        mapped = np.asarray(model.mapping(state, inputs))
        assert np.isfinite(mapped).all()
        assert year_step == 360 and len(phase_observations) == 12
        difference = mapped-state
        monthly = np.asarray([record["values"] for record in phase_observations])
        row = dict(year=year, residual=float(np.max(abs(difference))), seconds=time.perf_counter()-begin, fields=[], phase_observations=list(phase_observations), annual_observation_mean=monthly.mean(axis=0).tolist())
        offset = 0
        for field in partition["fields"]:
            count = field["coordinates"]
            value = float(np.max(abs(difference[offset:offset+count])))
            row["fields"].append(dict(field=field["field"], scaled_residual=value, physical_residual=value*field["physical_scale"]))
            offset += count
        assert offset == state.size
        report["years"].append(row)
        report["new_ocean_steps"] += 360
        state = mapped
        if year in (10, 15, 20) or row["residual"] < 1e-10:
            path = directory / f"year-{year}.npz"
            np.savez_compressed(path, state=state)
            row["packed_state"] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        save()
        print(json.dumps(dict(year=year, residual=row["residual"], seconds=row["seconds"])), flush=True)
        if row["residual"] < 1e-10:
            break
report.update(status="measured", final_residual=report["years"][-1]["residual"], residual_gate_passed=report["years"][-1]["residual"] < 1e-10)
model.prepared._compiled_step = native_step
save()
