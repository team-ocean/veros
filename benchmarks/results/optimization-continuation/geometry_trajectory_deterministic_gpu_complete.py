"""Run the complete native geometry case on its declared resolved GPU configuration."""

from pathlib import Path
import hashlib
import json
import os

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
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true"
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  XLA_PYTHON_CLIENT_MEM_FRACTION="0.90",
                  JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure
configure("gpu")
from veros import runtime_settings
for name, expected in compatibility["runtime_requirements"].items():
    assert getattr(runtime_settings, name) == expected, name
from benchmarks.ad_demos.__main__ import worker

directory = root / "geometry-trajectory-deterministic-gpu-complete"
assert not directory.exists()
directory.mkdir()
config = dict(
    setup="global_4deg", mode="study", physics="default", device="gpu", steps=None,
    spinup_steps=0, neutral_policy="nonstable", ram_checkpoints=4, disk_checkpoints=0,
    gradient_finer_scales=tuple(proof["additional_gradient_scales"]),
    execution_variant="deterministic", xla_flags=os.environ["XLA_FLAGS"], allocator_fraction="0.90",
)
assert config["gradient_finer_scales"] == (4e-10, 3e-10)
manifest = dict(
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    config=config,
    parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in (proof_path, compatibility_path)],
    scope="Fresh full original geometry_trajectory program with thirty-day responses, native default physics "
          "and nonstable neutral policy. Explicit deterministic GPU execution, 0.90 process-local allocator, "
          "and additional gradient scales 4e-10 and 3e-10. Recompute response validation, inverse fit, held-out "
          "tests, conservative refined reference, realization, grid/depth design and every original check. "
          "No measured prefix, cached objective, derivative, fitted control or acceptance outcome is reused.",
)
(directory / "execution.json").write_text(json.dumps(manifest, indent=2) + "\n")
worker("geometry_trajectory", config, directory / "result.json")
