"""Measure one current native refined global checkpoint reverse step."""

from pathlib import Path
import gc
import hashlib
import json
import os
import time
import traceback

os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.90", JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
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
from veros.checkpointing import BinomialSchedule, CheckpointedIntegrator

root = Path(__file__).resolve().parent
paths = [root / name for name in ("geometry-trajectory-rollout-frontier/result.json", "global-wet-storage-verification-current.json", "geometry-trajectory-validation-resume/result.json")]
frontier, support, settings_parent = [json.loads(path.read_text()) for path in paths]
assert frontier["status"] == "measured" and support["status"] == "passed"
record = next(row for row in frontier["snapshots"] if row["model"] == "fine" and row["role"] == "base")
assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
for name in ("benchmarks/ad_demos/geometry_reference.py", "benchmarks/ad_demos/grid_reference.py", "veros/core/geometry.py", "veros/core/numerics.py"):
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == frontier["provenance"]["source_sha256"][name], name
directory = root / "global-fine-checkpoint-vjp-gpu-expanded-allocator"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
config = dict(frontier["config"], device="gpu", artifact_directory=str(directory))
started = time.perf_counter()
report = dict(status="running", config=config, producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths], restart=record, provenance=collect(config, source_directory=directory / "sources"), completed_case=False, new_original_ocean_steps=0, scope="One current-source full-carry checkpoint adjoint on the actual refined global geometry, with a 0.90 process-local GPU allocator fraction. Record the actual allocator limit and static reverse-buffer estimate before execution. Restore the preserved fitted-grid day-one native carry, with its original physical parameters and current pressure acceptance rule. This measures native reverse execution and memory without a repeated remap, root, spectrum, annual response or complete geometry objective. A finite pullback alone does not verify its accuracy.")


def save():
    report["seconds"] = time.perf_counter()-started
    write_result(output, report)


save()
try:
    report["phase"] = "refined_setup"
    save()
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    assert not ocean.sim.state.settings.enable_tke_positive_diffusion
    for name, value in settings_parent["native_model_settings"].items():
        assert dict(ocean.sim.state.settings.items())[name] == value, name
    jax.clear_caches()
    gc.collect()
    reference = RefinedGeometry(ocean, 2)
    report["fine_settings"] = dict(reference.simulation.state.settings.items())
    report["phase"] = "restore_exact_native_carry"
    save()
    with np.load(record["path"]) as archive:
        assert set(archive.files) == set(reference.template.variables.fields())
        carry = reference.prepared.replace_variables(reference.template, **{name: jnp.asarray(archive[name]) for name in archive.files})
    reference.prepared.check_status(carry)
    parameters = {name: jnp.asarray(getattr(ocean.sim.state.settings, name), dtype=jnp.float64) for name in ("K_iso_0", "c_k")}
    report["runtime_parameters"] = {name: float(value) for name, value in parameters.items()}
    jax.block_until_ready((carry, parameters))
    report["state_bytes"] = sum(leaf.size*leaf.dtype.itemsize for leaf in jax.tree.leaves(carry))
    report["fine_dt_seconds"] = reference.simulation.state.settings.dt_tracer
    report["restart_time_seconds"] = float(carry.variables.time)
    jax.clear_caches()
    gc.collect()
    report["phase"] = "native_checkpoint_reverse"
    save()
    driver = CheckpointedIntegrator(reference.prepared, terminal_objective=lambda state: jnp.mean(state.variables.temp[..., state.variables.tau]))

    report["allocator_fraction"] = os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]
    report["allocator_statistics_before"] = jax.devices("gpu")[0].memory_stats()
    adjoint_shape = jax.eval_shape(driver._terminal, carry, parameters)[1][0]
    report["compiled_reverse_memory"] = driver._memory_analysis(driver._reverse, carry, parameters, {}, adjoint_shape)
    save()

    def observer(index, state):
        report["new_original_ocean_steps"] = index+1
        report["phase"] = "native_reverse_after_forward"
        save()

    result = driver.value_and_grad(carry, parameters=parameters, n_steps=1, schedule=BinomialSchedule(1, ram_checkpoints=1), max_checkpoint_ram_bytes=report["state_bytes"], observer=observer)
    jax.block_until_ready(result)
    reference.prepared.check_status(result.final)
    report.update(phase="save_completed_pullback", value=float(result.value), checkpoint_statistics=result.statistics, finite_gradient_fields=[], nonfinite_gradient_fields=[])
    save()
    arrays = {}
    for name, value in result.gradient.variables.items():
        if value.dtype != jax.dtypes.float0:
            array = np.asarray(value)
            arrays[name] = array
            report["finite_gradient_fields" if np.isfinite(array).all() else "nonfinite_gradient_fields"].append(name)
    arrays.update({"parameter_"+name: np.asarray(value) for name, value in result.parameter_gradient.items()})
    path = directory / "physical-cotangent.npz"
    np.savez_compressed(path, **arrays)
    report["physical_cotangent"] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    save()
    assert all(np.isfinite(value).all() for value in arrays.values()) and np.isfinite(report["value"]), "Native fine-grid pullback is nonfinite"
    report.update(status="measured", phase="complete")
    save()
except Exception:
    report.update(status="error", error=traceback.format_exc())
    save()
    raise
