"""Measure steady native-map relaxation before another global root solve."""

from pathlib import Path
import hashlib
import json
import os
import sys
import time
import traceback

root = Path(__file__).resolve().parent
paths = [root / name for name in (
    "geometry-equilibrium-gpu-current/result.json",
    "geometry-equilibrium-gpu-current/progress.json",
    "global-seasonal-residual-fields.json",
    "current-global-source-compatibility.json",
    "global-equilibrium-polynomial-deterministic-gpu/result.json",
)]
preparation, progress, partition, compatibility, correction = [json.loads(path.read_text()) for path in paths]
assert compatibility["status"] == "passed" and correction["status"] == "measured"
for record in compatibility["sources"]:
    assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["after_sha256"]
assert "xla_gpu_deterministic_ops" not in os.environ.get("XLA_FLAGS", "")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true"
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure
configure("gpu")
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros.adjustment import ImplicitResponse
from veros.ocean_response import OceanMap
import veros.checkpointing as checkpointing

directory = root / "global-equilibrium-forward-preparation-deterministic-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
started = time.perf_counter()
config = dict(preparation["config"], artifact_directory=str(directory),
              execution_variant="deterministic", xla_flags=os.environ["XLA_FLAGS"])
checkpoints = (0, 1, 4, 16, 64, 128, 360, 720, 1440, 2880, 3600)
report = dict(
    status="running", config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],
    provenance=collect(config, source_directory=directory / "sources"),
    planned_additional_maps=3600, checkpoint_iterations=checkpoints,
    original_state_tolerance=progress["engines"][0]["state_tolerance"],
    ordinary_maps=0, samples=[], completed_case=False,
    scope="Apply the original phase-reset one-day equilibrium map repeatedly to the saved last linear state. "
          "This is steady-map relaxation, not an ordinary seasonal integration. Use deterministic-XLA execution; "
          "verify bitwise first-map replay and save bounded preparation checkpoints. Retain the original state "
          "tolerance. No linear solve, stability, implicit sensitivity, physical positivity or case is accepted.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


def reject(*args, **kwargs):
    raise AssertionError("Forward preparation must not execute derivatives, implicit solves or checkpoint adjoints")


ImplicitResponse.__init__ = checkpointing.CheckpointStore.__init__ = reject
save()
try:
    ocean = ResearchOcean(config, CASES["geometry_equilibrium"])
    from veros import runtime_settings
    for name, expected in compatibility["runtime_requirements"].items():
        assert getattr(runtime_settings, name) == expected, name
    assert "veros.core.external.solvers.petsc_jax" not in sys.modules
    _, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    model = OceanMap(ocean.prepared, parameters, ocean.observe, period_steps=1, phases=(), ram_checkpoints=4)
    model.product = model.transpose = model.observation_product = model.observation_transpose = reject
    checkpoint = progress["engines"][0]["latest_linear_state"]
    assert hashlib.sha256(Path(checkpoint["path"]).read_bytes()).hexdigest() == checkpoint["sha256"]
    report["restart"] = checkpoint
    report["model_settings"] = dict(ocean.sim.state.settings.items())
    with np.load(checkpoint["path"]) as data:
        state, inputs = data["state"], data["inputs"]
    input_copy = inputs.copy()
    assert state.size == model.state.size == 2332800
    assert [(name, len(indices)) for name, indices, _ in model.state.fields] == [
        (row["field"], row["coordinates"]) for row in partition["fields"]]
    mapped = np.asarray(model.mapping(state, inputs))
    repeated = np.asarray(model.mapping(state, inputs))
    report["ordinary_maps"] += 2
    report["initial_map_bitwise_repeatable"] = bool(np.array_equal(mapped, repeated))
    save()
    assert report["initial_map_bitwise_repeatable"]
    for iteration in range(3601):
        residual = float(np.max(abs(mapped - state)))
        assert np.isfinite(mapped).all() and np.array_equal(inputs, input_copy)
        if iteration in checkpoints or residual <= report["original_state_tolerance"]:
            target = directory / f"iteration-{iteration}.npz"
            np.savez_compressed(target, state=state, inputs=inputs, value=mapped)
            row = dict(iteration=iteration, residual=residual, fields=[],
                       packed_state=dict(path=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
            offset = 0
            for field in partition["fields"]:
                count = field["coordinates"]
                difference = mapped[offset:offset + count] - state[offset:offset + count]
                row["fields"].append(dict(field=field["field"], maximum_scaled_residual=float(np.max(abs(difference))),
                                          maximum_physical_residual=float(np.max(abs(difference))) * field["physical_scale"]))
                offset += count
            assert offset == state.size
            report["samples"].append(row)
            report["phase"] = f"iteration_{iteration}"
            save()
        if residual <= report["original_state_tolerance"] or iteration == 3600:
            break
        state = mapped
        mapped = np.asarray(model.mapping(state, inputs))
        report["ordinary_maps"] += 1
    report.update(status="measured", phase="complete", state_gate_passed=bool(residual <= report["original_state_tolerance"]))
    assert "veros.core.external.solvers.petsc_jax" not in sys.modules
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
