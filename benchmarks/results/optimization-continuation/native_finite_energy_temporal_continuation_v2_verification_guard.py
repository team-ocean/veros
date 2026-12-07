"""Bound saved-array temporal verification without model or AD calls."""

import json
import os
from pathlib import Path
import sys
import psutil
from benchmarks.ad_demos.baseline import guarded

root = Path(__file__).resolve().parent
spec = json.loads((root / "native-finite-energy-temporal-continuation-v2-specification.json").read_text())
budget = spec["saved_verification_budget"]
budget["admission_available_mib"] = budget["process_memory_mib"] + budget["available_reserve_mib"]
destination = root / "native-finite-energy-temporal-continuation-v2-verification-guard.json"
assert not destination.exists() and not (root / "native-finite-energy-temporal-continuation-v2-verification.json").exists()
assert psutil.virtual_memory().available / 2**20 >= budget["admission_available_mib"]
overlap = []
for process in psutil.process_iter(["pid", "name", "cmdline"]):
    if process.pid == os.getpid() or "python" not in (process.info["name"] or "").lower():
        continue
    if any(str(root) in part and part.endswith(".py") for part in (process.info["cmdline"] or [])):
        overlap.append(process.pid)
assert not overlap, dict(overlapping_numerical_processes=overlap)
os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
os.environ.update(PYTHONPATH=str(Path.cwd()), VEROS_USE_SPECIAL_TDMA="1", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2", MALLOC_TRIM_THRESHOLD_="65536",
                  JAX_COMPILATION_CACHE_DIR=str(Path(".cache/optimization-debug/resume/jax-cpu").resolve()))
result = guarded([sys.executable, str(root / "native_finite_energy_temporal_continuation_v2_verification.py")], destination,
                 timeout=budget["timeout_seconds"], memory_mib=budget["process_memory_mib"],
                 reserve_mib=budget["available_reserve_mib"])
print(json.dumps(result), flush=True)
