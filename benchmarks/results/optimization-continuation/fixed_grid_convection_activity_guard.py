"""Admit the serial fixed-grid convective-activity replay."""

import json
import os
from pathlib import Path
import subprocess
import sys

import psutil
from benchmarks.ad_demos.baseline import guarded

root = Path(__file__).resolve().parent
spec = json.loads((root / "fixed-grid-convection-activity-specification.json").read_text())
budget = spec["budget"]
destination = root / "fixed-grid-convection-activity-gpu-guard.json"
assert not destination.exists()
assert not (root / "fixed-grid-convection-activity-gpu").exists()
available = psutil.virtual_memory().available / 2**20
free = int(subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
).strip())
assert available >= budget["admission_available_mib"], available
assert free >= budget["minimum_free_GPU_mib"], free
jobs = []
for process in psutil.process_iter(["pid", "name", "cmdline"]):
    if process.pid == os.getpid() or "python" not in (process.info["name"] or "").lower():
        continue
    command = process.info["cmdline"] or []
    if any("benchmarks.ad_demos" in part or part.endswith("_gpu.py")
           or "passage_stratified_rest" in part for part in command):
        jobs.append(dict(pid=process.pid, command=command))
assert not jobs, jobs
os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
os.environ.update(
    PYTHONPATH=str(Path.cwd()), VEROS_USE_SPECIAL_TDMA="1", OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2", MALLOC_TRIM_THRESHOLD_="65536",
    VEROS_ASSET_DIR=str(Path(".cache/optimization-debug/resume/assets").resolve()),
    JAX_COMPILATION_CACHE_DIR=str(Path(".cache/optimization-debug/resume/jax-gpu").resolve()),
)
result = guarded([sys.executable, str(root / "fixed_grid_convection_activity_probe.py")], destination,
                 timeout=budget["timeout_seconds"], memory_mib=budget["process_memory_mib"],
                 reserve_mib=budget["available_reserve_mib"])
print(json.dumps(result), flush=True)
