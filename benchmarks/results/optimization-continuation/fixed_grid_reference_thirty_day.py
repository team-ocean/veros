"""Advance the frozen independent grid reference to thirty days without AD."""

import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  XLA_PYTHON_CLIENT_MEM_FRACTION="0.80",
                  XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos import fixed_grid
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.geometry_reference import RefinedGeometry
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean

root = Path(__file__).resolve().parent
spec_path = root / "fixed-grid-reference-thirty-day-specification.json"
spec = json.loads(spec_path.read_text())
parent_path = Path(spec["parent"]["path"])
parent = json.loads(parent_path.read_text())
assert parent["status"] == "passed"
directory = root / "fixed-grid-reference-thirty-day-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()


def ref(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"]
    return Path(item["path"])


checked(spec["parent"])
proof = json.loads(checked(spec["reference_verification"]).read_text())
assert proof["status"] == "passed" and proof["one_day_scientific_gate_passes"]
for name, digest in parent["provenance"]["source_sha256"].items():
    assert ref(name)["sha256"] == digest
config = dict(parent["config"], steps=30, artifact_directory=str(directory))
report = dict(status="running", stage="restore_reference", producer=ref(__file__),
              parent=ref(parent_path), specification=ref(spec_path), config=config,
              provenance=collect(config, source_directory=directory / "sources"),
              completed_reference_steps=0, reused_reference_steps=2, samples=[], CFL=[],
              AD_calls=0, candidate_evaluations=0, completed_scientific_grid_study=False)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def restore(prepared, template, item):
    with np.load(checked(item)) as archive:
        assert set(archive.files) == set(template.variables.fields())
        data = {}
        for name in archive.files:
            value = jax.device_put(archive[name], device=jax.devices("gpu")[0])
            value.block_until_ready()
            data[name] = value
    result = prepared.replace_variables(template, **data)
    prepared.check_status(result)
    return result


def snapshot(name, carry):
    path = directory / (name + ".npz")
    assert not path.exists()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for key, value in carry.variables.items():
            temporary = jax.device_put(value, device=jax.devices("gpu")[0], may_alias=False)
            with archive.open(key + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asarray(temporary), allow_pickle=False)
            del temporary
    return ref(path)


save()
try:
    coarse_parent = json.loads(checked(parent["parent"]).read_text())
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    ocean.initial = restore(ocean.prepared, ocean.initial, coarse_parent["reference_state"])
    fixed_grid.fixed_salinity_conductance(ocean.sim, float(ocean.initial.variables.dzt[-1]))
    ocean.prepared = ocean.sim.prepare_integrator(record_diagnostics=(), checkpoint=True)
    reference = RefinedGeometry(ocean, 2)
    settings = reference.simulation.state.settings
    assert dict(settings.items()) == parent["fine_settings"]
    carry = restore(reference.prepared, reference.template, parent["fine_one_day"])
    assert float(carry.variables.time) == 86400 and int(carry.variables.itt) == 2
    areas = fixed_grid.regional_areas(carry.variables, settings, spec["regions_degrees"])
    edges = jnp.asarray(spec["depth_edges_m"])
    observe = jax.jit(lambda current: fixed_grid.observe(current, areas, edges))
    assert np.allclose(np.asarray(observe(carry)), parent["reference_profiles"], rtol=1e-12, atol=1e-10)

    def cfl(current):
        vs = current.variables
        u = jnp.max(abs(vs.u[2:-2, 2:-2, :, vs.tau]) * vs.maskU[2:-2, 2:-2]
                    / (vs.cost[None, 2:-2, None] * vs.dxt[2:-2, None, None]))
        v = jnp.max(abs(vs.v[2:-2, 2:-2, :, vs.tau]) * vs.maskV[2:-2, 2:-2]
                    / vs.dyt[None, 2:-2, None])
        width = vs.dzt * jnp.where(vs.maskT[2:-2, 2:-2], vs.hfacT[2:-2, 2:-2], 1)
        w = jnp.max(abs(vs.w[2:-2, 2:-2, :, vs.tau]) * vs.maskW[2:-2, 2:-2] / width)
        return jnp.stack((jnp.maximum(u, v), w)) * settings.dt_tracer

    cfl = jax.jit(cfl)
    report["fine_settings"] = dict(settings.items())
    report["stage"] = "ordinary_reference"
    save()
    for step in range(3, 61):
        carry, _ = reference.prepared.step(carry)
        reference.prepared.check_status(carry)
        report["completed_reference_steps"] += 1
        numbers = np.asarray(cfl(carry))
        report["CFL"].append(dict(step=step, horizontal=float(numbers[0]), vertical=float(numbers[1])))
        if not np.isfinite(numbers).all() or np.max(numbers) > spec["maximum_CFL"]:
            report["failed_state"] = snapshot(f"failed-step-{step}", carry)
            raise ValueError(f"reference CFL screen at step {step}")
        if step in (20, 40, 60):
            assert float(carry.variables.time) == step * settings.dt_tracer
            report["samples"].append(dict(day=step // 2, actual_time_seconds=float(carry.variables.time),
                                            profiles=np.asarray(observe(carry)).tolist(),
                                            state=snapshot(f"day-{step // 2}", carry)))
        save()
    report.update(status="passed", stage="complete", device_memory=jax.devices("gpu")[0].memory_stats(),
                  scope="Frozen independent 180x80x30 reference advanced from the verified day-one endpoint through day thirty. No candidate geometry, optimization or AD enters this worker. The fixed-domain coarse thirty-day scientific objective remains a separate unperformed gate.")
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
finally:
    save()
print(json.dumps(dict(status=report["status"], stage=report["stage"], seconds=report["seconds"])), flush=True)
