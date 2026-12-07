"""Localize the grid derivative at native refined initial reconstruction."""

from pathlib import Path
import gc
import hashlib
import json
import os
import sys
import time
import traceback
import zipfile

root = Path(__file__).resolve().parent
paths = [root / name for name in (
    "geometry-grid-initial-product/result.json",
    "geometry-initial-product-verification.json",
    "geometry-grid-control-topology-verified/result.json",
    "current-global-source-compatibility.json",
)]
parent, proof, topology, compatibility = [json.loads(path.read_text()) for path in paths]
assert parent["status"] == "measured" and proof["status"] == compatibility["status"] == "passed"
assert parent["initial_product_verified"]
for record in compatibility["sources"]:
    assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["after_sha256"]
assert "xla_gpu_deterministic_ops" not in os.environ.get("XLA_FLAGS", "")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true"
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  XLA_PYTHON_CLIENT_MEM_FRACTION="0.90",
                  JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure
configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.geometry_reference import RefinedGeometry
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response

paths.extend(root / name for name in ("geometry-refined-initial-product-gpu/result.json", "geometry-refined-initial-product-gpu-guard.json"))
stopped, guard = [json.loads(path.read_text()) for path in paths[-2:]]
assert guard["status"] == "resource_stop" and guard["stop_reason"] == "process_memory_limit"
assert stopped["initial_jvp"] and not stopped["samples"]
assert hashlib.sha256(Path(stopped["producer"]["path"]).read_bytes()).hexdigest() == stopped["producer"]["sha256"]
assert hashlib.sha256(Path(stopped["initial_jvp"]["path"]).read_bytes()).hexdigest() == stopped["initial_jvp"]["sha256"]
directory = root / "geometry-refined-initial-product-resume-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
config = dict(parent["config"], device="gpu", artifact_directory=str(directory),
              execution_variant="deterministic", xla_flags=os.environ["XLA_FLAGS"], allocator_fraction="0.90")
started = time.perf_counter()
report = dict(
    status="running", config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    provenance=collect(config, source_directory=directory / "sources"), samples=[], new_ocean_steps=0,
    completed_case=False, relative_tolerance=2e-3, absolute_tolerance=1e-8,
    scope="Resume the saved refined-initial JVP after its host-memory stop. Require bitwise replay of all "
          "initial floating fields, forbid new AD, then compare every floating variable separately with paired "
          "nonlinear control/reconstruction evaluations. Use explicit deterministic GPU execution and 0.90 "
          "allocator fraction. Stop at two all-field matches among the nine original scales. No ocean "
          "integration, endpoint projection, adjoint, thirty-day objective or matrix case is accepted.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def record(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write_array(archive, name, value):
    with archive.open(name + ".npy", "w", force_zip64=True) as stream:
        np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)


def reject(*args, **kwargs):
    raise AssertionError("Initial reconstruction audit must not integrate the ocean")


save()
try:
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    from veros import runtime_settings
    for name, expected in compatibility["runtime_requirements"].items():
        assert getattr(runtime_settings, name) == expected, name
    assert "veros.core.external.solvers.petsc_jax" not in sys.modules
    response = Response(ocean, jnp.asarray([12, 13, 14, 15]), config)
    fit = jnp.asarray(topology["point"])
    point = fit[2:3]
    report["point"] = fit.tolist()
    report["phase"] = "coarse_controls"
    save()
    controls = lambda grid: ocean.controls(response.full(fit.at[2].set(grid[0])))
    carry, parameters = controls(point)
    ocean.prepared.check_status(carry)
    jax.clear_caches()
    gc.collect()
    report["phase"] = "refined_setup"
    save()
    reference = RefinedGeometry(ocean, 2)
    report["fine_settings"] = dict(reference.simulation.state.settings.items())
    ocean.prepared.step = ocean.prepared.advance = reject
    reference.prepared.step = reference.prepared.advance = reject
    jax.clear_caches()
    gc.collect()
    initial = jax.jit(reference.initial)
    jax.jvp = jax.grad = jax.value_and_grad = reject
    report["phase"] = "exact_initial_replay"
    save()
    value = initial(carry)
    jax.block_until_ready(value)
    reference.prepared.check_status(value)
    fields = stopped["floating_fields"]
    replay = []
    with np.load(stopped["initial_jvp"]["path"]) as archive:
        for name in fields:
            identical = bool(np.array_equal(np.asarray(getattr(value.variables, name)), archive["value_" + name]))
            replay.append(dict(field=name, bitwise_equal=identical))
    report["initial_replay"] = replay
    report["floating_fields"] = fields
    report["initial_jvp"] = stopped["initial_jvp"]
    report["new_jvp_evaluations"] = 0
    save()
    assert all(row["bitwise_equal"] for row in replay)
    del value, carry
    for epsilon in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6):
        if sum(sample["all_fields_passed"] for sample in report["samples"]) >= 2:
            break
        report["phase"] = f"epsilon_{epsilon}"
        save()
        plus = initial(controls(point + epsilon)[0])
        minus = initial(controls(point - epsilon)[0])
        jax.block_until_ready((plus, minus))
        reference.prepared.check_status(plus)
        reference.prepared.check_status(minus)
        row = dict(epsilon=epsilon, fields=[])
        target = directory / f"epsilon-{epsilon}.npz"
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for name in fields:
                positive = np.asarray(getattr(plus.variables, name))
                negative = np.asarray(getattr(minus.variables, name))
                with np.load(report["initial_jvp"]["path"]) as saved:
                    derivative = saved["tangent_" + name]
                secant = (positive - negative) / (2 * epsilon)
                error, norm = float(np.linalg.norm(secant - derivative)), float(np.linalg.norm(derivative))
                row["fields"].append(dict(field=name, error=error, tangent_norm=norm,
                                          passed=bool(np.isfinite(secant).all() and error <= 2e-3 * norm + 1e-8)))
                write_array(archive, "plus_" + name, positive)
                write_array(archive, "minus_" + name, negative)
        row["arrays"] = record(target)
        row["all_fields_passed"] = all(field["passed"] for field in row["fields"])
        report["samples"].append(row)
        del plus, minus
        save()
    report.update(status="measured", phase="complete", refined_initial_product_verified=bool(
        sum(sample["all_fields_passed"] for sample in report["samples"]) >= 2))
    assert "veros.core.external.solvers.petsc_jax" not in sys.modules
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
