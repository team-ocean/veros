"""Guard the saved-pressure stencil-footprint check."""

import json
import os
from pathlib import Path
import sys

import psutil
from benchmarks.ad_demos.baseline import guarded

root = Path(__file__).resolve().parent
spec = json.loads((root / "passage-pressure-footprint-specification-v1.json").read_text())
budget = spec["budget"]
destination = root / "passage-pressure-footprint-v1-guard.json"
assert not destination.exists()
assert not (root / "passage-pressure-footprint-v1.json").exists()
assert psutil.virtual_memory().available / 2**20 >= budget["process_memory_mib"] + budget["reserve_mib"]
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2")
result = guarded([sys.executable, str(root / "passage_pressure_footprint_check.py")], destination,
    timeout=budget["timeout_seconds"], memory_mib=budget["process_memory_mib"], reserve_mib=budget["reserve_mib"])
print(json.dumps(result), flush=True)
