"""Admit one serial resource-bounded smooth-front worker."""

import json
import os
from pathlib import Path
import subprocess
import sys
import psutil
from benchmarks.ad_demos.baseline import guarded

root = Path(__file__).resolve().parent
spec = json.loads((root / "passage-smooth-front-specification.json").read_text())
budget = spec["budget"]
assert not (root / "passage-smooth-front-gpu").exists()
destination = root / "passage-smooth-front-gpu-guard.json"
assert not destination.exists()
assert psutil.virtual_memory().available / 2**20 >= budget["admission_available_mib"]
free = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
assert free >= budget["minimum_free_gpu_mib"]
overlap = []
for process in psutil.process_iter(["pid", "name", "cmdline"]):
    if process.pid == os.getpid() or "python" not in (process.info["name"] or "").lower():
        continue
    command = process.info["cmdline"] or []
    if any(str(root) in part and part.endswith(".py") for part in command):
        overlap.append(process.pid)
assert not overlap, dict(overlapping_experiment_processes=overlap)
os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
os.environ.update(PYTHONPATH=str(Path.cwd()), VEROS_USE_SPECIAL_TDMA="1", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2", MALLOC_TRIM_THRESHOLD_="65536",
                  JAX_COMPILATION_CACHE_DIR=str(Path(".cache/optimization-debug/resume/jax-gpu").resolve()))
report = guarded([sys.executable, str(root / "passage_smooth_front.py")], destination,
                 timeout=budget["timeout_seconds"], memory_mib=budget["process_memory_mib"],
                 reserve_mib=budget["available_reserve_mib"])
print(json.dumps(report), flush=True)
