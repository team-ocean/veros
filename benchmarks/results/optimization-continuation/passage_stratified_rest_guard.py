"""Resource guard for the matched rest discrimination."""

import json
import os
from pathlib import Path
import subprocess
import sys
import psutil
from benchmarks.ad_demos.baseline import guarded

root = Path(__file__).resolve().parent
spec = json.loads((root / "passage-stratified-rest-specification.json").read_text())
budget = spec["budget"]
assert psutil.virtual_memory().available / 2**20 >= 5500
free = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
assert free >= 7000
os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
os.environ.update(PYTHONPATH=str(Path.cwd()), VEROS_USE_SPECIAL_TDMA="1", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2", MALLOC_TRIM_THRESHOLD_="65536",
                  JAX_COMPILATION_CACHE_DIR=str(Path(".cache/optimization-debug/resume/jax-gpu").resolve()))
destination = root / "passage-stratified-rest-gpu-guard.json"
assert not destination.exists()
print(json.dumps(guarded([sys.executable, str(root / "passage_stratified_rest.py")], destination,
                        timeout=budget["timeout_seconds"], memory_mib=4000, reserve_mib=1500)), flush=True)
