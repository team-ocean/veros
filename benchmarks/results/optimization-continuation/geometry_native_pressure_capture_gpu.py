"""Capture one native pressure problem and verify ordinary endpoint replay."""

from pathlib import Path
import ctypes
import gc
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
parent_path = root / "geometry-inverse-transpose-localization-gpu/result.json"
parent = json.loads(parent_path.read_text())
for name, digest in parent["provenance"]["source_sha256"].items():
    if not name.endswith("/triage.py"):
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_FLAGS=parent["config"]["xla_flags"],
                  XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.90",
                  JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean

assert jax.default_backend() == "gpu"
directory = root / "geometry-native-pressure-capture-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
config = dict(parent["config"], artifact_directory=str(directory))
report = dict(
    status="running", config=config, phase="setup", problems=[], endpoint_comparisons=[],
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"), new_ad_products=0, completed_case=False,
    scope="At the source-bound failing inverse's baseline geometry, run one ordinary timestep, then replay it "
          "with an observation-only host callback after the unchanged native pressure solve. Capture its forcing, "
          "boundary, preconditioned coefficients and raw pressure solution. Require bitwise endpoint agreement "
          "in every floating variable. No timestep derivative or complete case is accepted.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def release():
    jax.clear_caches()
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)


save()
try:
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    initial, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    frame = next(row["arrays"] for row in parent["tangents"] if row["boundary"] == 0)
    with Path(frame["path"]).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == frame["sha256"]
    with np.load(frame["path"]) as arrays:
        assert all(np.array_equal(value, arrays["value_" + name]) for name, value in initial.variables.items()
                   if np.issubdtype(value.dtype, np.floating))
    report["initial_matches_saved_geometry"] = True
    report["model_settings"] = dict(ocean.sim.state.settings.items())
    release()
    report["phase"] = "ordinary_step"
    save()
    ordinary, _ = ocean.prepared.step(initial, parameters=parameters)
    ocean.prepared.check_status(ordinary)
    jax.block_until_ready(ordinary)
    solver = ocean.prepared._template._linear_solver
    original = solver._linear_solve
    offsets = solver._coefficients[1]

    def capture(forcing, boundary, coefficients, solution, converged):
        diagonals, mask, scale = coefficients
        path = directory / ("pressure-" + str(len(report["problems"])) + ".npz")
        np.savez_compressed(path, forcing=forcing, boundary=boundary, mask=mask, scale=scale,
                            solution=solution, converged=converged, offsets=np.asarray(offsets),
                            **{"diagonal_" + str(index): value for index, value in enumerate(diagonals)})
        report["problems"].append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        save()

    def observed(forcing, boundary, coefficients):
        solution, converged = original(forcing, boundary, coefficients)
        jax.debug.callback(capture, forcing, boundary, coefficients, solution, converged, ordered=True)
        return solution, converged

    solver._linear_solve = observed
    release()
    report["phase"] = "observed_replay"
    save()
    replayed, _ = ocean.prepared.step(initial, parameters=parameters)
    ocean.prepared.check_status(replayed)
    jax.block_until_ready(replayed)
    jax.effects_barrier()
    for name, value in ordinary.variables.items():
        if not np.issubdtype(value.dtype, np.floating):
            continue
        expected, actual = np.asarray(value), np.asarray(getattr(replayed.variables, name))
        report["endpoint_comparisons"].append(dict(field=name, bitwise_equal=bool(np.array_equal(actual, expected)),
                                                  ordinary_sha256=hashlib.sha256(expected.tobytes()).hexdigest(),
                                                  replay_sha256=hashlib.sha256(actual.tobytes()).hexdigest()))
    assert len(report["problems"]) == 1
    assert all(row["bitwise_equal"] for row in report["endpoint_comparisons"])
    report.update(status="measured", phase="complete", new_ocean_steps=2)
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
