"""Admit one bounded compile-only run on the published research stack."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import psutil

from benchmarks.ad_demos.baseline import guarded


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


root = Path(__file__).resolve().parent
profile = json.loads((root / "published-reverse-compile-v1-specification.json").read_text())
prior = root / profile["input_specification"]
assert sha256(prior) == profile["input_specification_sha256"]
lowering = root / profile["lowering_result"]
assert sha256(lowering) == profile["lowering_result_sha256"]
expected_ir = json.loads(lowering.read_text())["stablehlo_sha256"]
spec = json.loads(prior.read_text())
budget = profile["budget"]
source, assets = sys.argv[1:]
checkout, assets = Path(source).resolve(strict=True), Path(assets).resolve(strict=True)
output = root / "published-reverse-compile-v1" / "result.json"
destination = root / "published-reverse-compile-v1-guard.json"
assert not output.exists() and not destination.exists()

producer = root / "published_reverse_compile_v1.py"
assert sha256(producer) == profile["producer_sha256"]
assert sha256(root / spec["reference"]) == spec["reference_sha256"]
assert all(sha256(assets / name) == expected for name, expected in spec["inputs"].items())
(extension,) = (checkout / "veros/core/special").glob("tdma_cuda_*.so")
assert sha256(extension) == spec["gpu_extension_sha256"]
os.chdir(checkout)
assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == spec["published_research_head"]
assert not subprocess.check_output(["git", "status", "--porcelain"], text=True)
assert psutil.virtual_memory().available / 2**20 >= budget["process_memory_mib"] + budget["reserve_mib"]
free = int(
    subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
)
assert free >= budget["minimum_free_gpu_mib"], free
pids = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
for pid in pids.split():
    try:
        cmdline = psutil.Process(int(pid)).cmdline()
    except psutil.NoSuchProcess:
        continue
    assert all("veros" not in arg and "optimization-continuation" not in arg for arg in cmdline), pid

os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
os.environ.update(
    VEROS_ASSET_DIR=str(assets),
    VEROS_USE_SPECIAL_TDMA="1",
    JAX_PLATFORMS="cuda,cpu",
    JAX_ENABLE_COMPILATION_CACHE="false",
    XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1",
    XLA_PYTHON_CLIENT_PREALLOCATE="false",
    XLA_PYTHON_CLIENT_MEM_FRACTION=str(budget["jax_gpu_memory_fraction"]),
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MALLOC_ARENA_MAX="2",
    MALLOC_TRIM_THRESHOLD_="65536",
    PYTHONPATH=str(checkout),
)
command = [sys.executable, str(producer), str(output), expected_ir]
report = guarded(
    command,
    destination,
    timeout=budget["timeout_seconds"],
    memory_mib=budget["process_memory_mib"],
    reserve_mib=budget["reserve_mib"],
)
report.update(lane="compile-only", command=command, admission_free_gpu_mib=free, public_head=spec["published_research_head"])
destination.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)
