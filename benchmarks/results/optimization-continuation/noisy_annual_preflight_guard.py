"""Admit and guard the specified annual numerical preflight."""

import json
import os
from pathlib import Path
import subprocess
import sys

import psutil

from benchmarks.ad_demos.baseline import guarded


root = Path(__file__).resolve().parent
spec = json.loads((root / "noisy-annual-prediction-specification.json").read_text())
budget = spec["budget"]
destination = root / "noisy-annual-fixed-preflight-gpu-guard.json"
assert not destination.exists()
assert not (root / "noisy-annual-fixed-preflight-gpu").exists()
available = psutil.virtual_memory().available / 2**20
free = int(subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
).strip())
assert available >= budget["admission_available_mib"], available
assert free >= budget["minimum_free_GPU_mib"], free
os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
os.environ.update(
    PYTHONPATH=str(Path.cwd()), VEROS_USE_SPECIAL_TDMA="1", OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2", MALLOC_TRIM_THRESHOLD_="65536",
    VEROS_ASSET_DIR=str(Path(".cache/optimization-debug/resume/assets").resolve()),
    JAX_COMPILATION_CACHE_DIR=str(Path(".cache/optimization-debug/resume/jax-gpu").resolve()),
)
report = guarded(
    [sys.executable, str(root / "noisy_annual_preflight.py")], destination,
    timeout=budget["preflight_timeout_seconds"], memory_mib=budget["process_memory_mib"],
    reserve_mib=budget["available_reserve_mib"],
)
print(json.dumps(report), flush=True)
