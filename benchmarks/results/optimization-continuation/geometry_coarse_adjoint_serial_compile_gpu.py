"""Measure the blocked native coarse checkpoint adjoint with serial compilation."""

from pathlib import Path
import gc
import hashlib
import json
import os
import time
import traceback

root = Path(__file__).resolve().parent
guard_path = root / "geometry-trajectory-deterministic-gpu-ram1-guard.json"
guard = json.loads(guard_path.read_text())
assert guard["status"] == "resource_stop" and guard["stop_reason"] == "process_memory_limit"
assert "xla_gpu_deterministic_ops" not in os.environ.get("XLA_FLAGS", "")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1"
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  XLA_PYTHON_CLIENT_MEM_FRACTION="0.90", JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure
configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros.checkpointing import BinomialSchedule, CheckpointedIntegrator

directory = root / "geometry-coarse-adjoint-serial-compile-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
config = dict(setup="global_4deg", mode="study", physics="default", device="gpu", steps=None,
              spinup_steps=0, neutral_policy="nonstable", ram_checkpoints=1, disk_checkpoints=0,
              execution_variant="deterministic_serial_compile", xla_flags=os.environ["XLA_FLAGS"], allocator_fraction="0.90")
started = time.perf_counter()
report = dict(
    status="running", config=config,
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent_guard=dict(path=str(guard_path), sha256=hashlib.sha256(guard_path.read_bytes()).hexdigest()),
    provenance=collect(config, source_directory=directory / "sources"), completed_case=False,
    compiler_flag_reference="https://raw.githubusercontent.com/openxla/xla/main/xla/debug_options_flags.cc",
    scope="Measure one native ten-step checkpoint adjoint from the baseline geometry after twenty ordinary "
          "steps, with one RAM slot and explicit single-thread GPU compilation. Use the original global "
          "partial-cell physics and a nonzero temperature cotangent. This isolates the checkpoint stage that "
          "exceeded host caps in the full case; it does not repeat the inverse objective or establish its "
          "derivative accuracy, a matched memory improvement, or a complete geometry case.",
)


def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)


save()
try:
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    initial, parameters = ocean.controls(jnp.zeros(16, dtype=jnp.float64))
    report["model_settings"] = dict(ocean.sim.state.settings.items())
    report["phase"] = "twenty_step_preparation"
    save()
    initial, _ = ocean.prepared.advance(initial, parameters=parameters, n_steps=20, final_only=True)
    ocean.prepared.check_status(initial)
    jax.block_until_ready(initial)
    driver = CheckpointedIntegrator(ocean.prepared, terminal_objective=lambda carry: jnp.asarray(0.0))
    shape = jax.eval_shape(driver._terminal, initial, parameters)[1][0]
    seed = jax.tree.map(lambda leaf: np.zeros(leaf.shape, dtype=jax.dtypes.float0) if leaf.dtype == jax.dtypes.float0
                        else jnp.zeros(leaf.shape, dtype=leaf.dtype), shape)
    seed = ocean.prepared.replace_variables(seed, temp=jnp.ones_like(initial.variables.temp) * 1e-6)
    gc.collect()
    report["phase"] = "native_checkpoint_adjoint"
    save()
    result = driver.value_and_grad(initial, parameters=parameters, terminal_cotangent=seed,
                                   n_steps=10, schedule=BinomialSchedule(10, ram_checkpoints=1))
    jax.block_until_ready(result)
    ocean.prepared.check_status(result.final)
    fields, nonfinite = [], []
    for name, value in result.gradient.variables.items():
        if value.dtype != jax.dtypes.float0:
            (fields if np.isfinite(np.asarray(value)).all() else nonfinite).append(name)
    report.update(status="measured", phase="complete", checkpoint_statistics=result.statistics,
                  finite_gradient_fields=fields, nonfinite_gradient_fields=nonfinite,
                  parameter_gradient={name: float(value) for name, value in result.parameter_gradient.items()},
                  value=float(result.value))
    assert not nonfinite and all(np.isfinite(value) for value in report["parameter_gradient"].values())
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
