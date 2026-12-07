"""Run the complete native geometry case on its declared resolved GPU configuration."""

from pathlib import Path
import hashlib
import json
import os
import time
import psutil

root = Path(__file__).resolve().parent
proof_path = root / "geometry-gpu-configured-gate-replay.json"
proof = json.loads(proof_path.read_text())
assert proof["status"] == "passed" and all(check["passed"] for check in proof["checks"])
for reference in proof["parents"]:
    assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
compatibility_path = root / "current-global-source-compatibility.json"
compatibility = json.loads(compatibility_path.read_text())
assert compatibility["status"] == "passed"
for record in compatibility["sources"]:
    assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["after_sha256"]
assert "xla_gpu_deterministic_ops" not in os.environ.get("XLA_FLAGS", "")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1"
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  XLA_PYTHON_CLIENT_MEM_FRACTION="0.90",
                  JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure
configure("gpu")
from veros import runtime_settings
for name, expected in compatibility["runtime_requirements"].items():
    assert getattr(runtime_settings, name) == expected, name
from benchmarks.ad_demos.__main__ import worker, write_result
from benchmarks.ad_demos.finite_response import FiniteResponse
from veros.checkpointing import CheckpointedIntegrator

directory = root / "geometry-trajectory-deterministic-gpu-serial-compile"
assert not directory.exists()
directory.mkdir()
config = dict(
    setup="global_4deg", mode="study", physics="default", device="gpu", steps=None,
    spinup_steps=0, neutral_policy="nonstable", ram_checkpoints=1, disk_checkpoints=0,
    gradient_finer_scales=tuple(proof["additional_gradient_scales"]),
    execution_variant="deterministic_serial_compile", xla_flags=os.environ["XLA_FLAGS"], allocator_fraction="0.90",
)
assert config["gradient_finer_scales"] == (4e-10, 3e-10)
manifest = dict(
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    config=config,
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in (proof_path, compatibility_path)],
    scope="Fresh full original geometry_trajectory program with thirty-day responses, native default physics "
          "and nonstable neutral policy. Explicit deterministic GPU execution, single-thread compilation, 0.90 process-local allocator, "
          "one RAM checkpoint, and additional gradient scales 4e-10 and 3e-10. Observation-only wrappers record adjoint call boundaries. Recompute response validation, inverse fit, held-out "
          "tests, conservative refined reference, realization, grid/depth design and every original check. "
          "No measured prefix, cached objective, derivative, fitted control or acceptance outcome is reused.",
)
(directory / "execution.json").write_text(json.dumps(manifest, indent=2) + "\n")
probe_path = root / "geometry-coarse-adjoint-serial-compile-gpu/result.json"
probe = json.loads(probe_path.read_text())
assert probe["status"] == "measured" and not probe["nonfinite_gradient_fields"]
assert len(probe["finite_gradient_fields"]) == 124
for name in ("geometry-coarse-adjoint-serial-compile-gpu/result.json", "geometry-coarse-adjoint-serial-compile-gpu-guard.json", "geometry-trajectory-deterministic-gpu-ram1-guard.json"):
    artifact = root / name
    manifest["parents"].append(dict(path=str(artifact),sha256=hashlib.sha256(artifact.read_bytes()).hexdigest()))
original_guard_path = root / "geometry-trajectory-deterministic-gpu-complete-guard.json"
original_guard = json.loads(original_guard_path.read_text())
assert original_guard["status"] == "resource_stop" and original_guard["stop_reason"] == "process_memory_limit"
manifest["parents"].append(dict(path=str(original_guard_path), sha256=hashlib.sha256(original_guard_path.read_bytes()).hexdigest()))
(directory / "execution.json").write_text(json.dumps(manifest, indent=2) + "\n")
started = time.perf_counter()
progress = dict(producer=manifest["producer"], events=[])
process = psutil.Process()

def mark(phase, **details):
    progress["events"].append(dict(phase=phase, seconds=time.perf_counter()-started,
        rss_mib=process.memory_info().rss/2**20, available_mib=psutil.virtual_memory().available/2**20, **details))
    write_result(directory / "progress.json", progress)

original_response_vjp = FiniteResponse.vjp
original_checkpoint_vjp = CheckpointedIntegrator.value_and_grad

def response_vjp(self, *args, **kwargs):
    mark("response_vjp_start")
    result = original_response_vjp(self, *args, **kwargs)
    mark("response_vjp_return")
    return result

def checkpoint_vjp(self, *args, **kwargs):
    schedule = kwargs.get("schedule")
    mark("checkpoint_start", n_steps=kwargs["n_steps"], schedule=str(schedule))
    result = original_checkpoint_vjp(self, *args, **kwargs)
    mark("checkpoint_return", n_steps=kwargs["n_steps"], statistics=result.statistics)
    return result

FiniteResponse.vjp = response_vjp
CheckpointedIntegrator.value_and_grad = checkpoint_vjp
mark("launch")
worker("geometry_trajectory", config, directory / "result.json")
mark("worker_return")
