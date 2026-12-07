"""Bound the separately admitted 120-step ordinary baseline continuation."""

import json
import os
from pathlib import Path
import sys

try:
    import mpi4py
except ImportError:
    pass
else:
    mpi4py.rc.initialize = False

import psutil
from benchmarks.ad_demos.baseline import guarded

root = Path(__file__).resolve().parent
spec = json.loads((root / 'annual-extended-baseline-wind-firststep-v1-specification.json').read_text())
budget = spec['budget']
destination = root / 'annual-extended-baseline-wind-firststep-v1-cpu-guard.json'
assert not destination.exists() and not (root / 'annual-extended-baseline-wind-firststep-v1-cpu').exists()
assert psutil.virtual_memory().available / 2**20 >= budget['process_memory_mib'] + budget['reserve_mib']
overlap = []
for process in psutil.process_iter(['pid', 'name', 'cmdline']):
    if process.pid == os.getpid() or 'python' not in (process.info['name'] or '').lower():
        continue
    if any(str(root) in item and item.endswith('.py') for item in (process.info['cmdline'] or [])):
        overlap.append(process.pid)
assert not overlap, dict(overlapping_numerical_processes=overlap)
os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
os.environ.update(PYTHONPATH=str(Path.cwd()), VEROS_BACKEND='numpy', VEROS_DEVICE='cpu', VEROS_FLOAT_TYPE='float64',
                  OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MALLOC_ARENA_MAX='2', MALLOC_TRIM_THRESHOLD_='65536')
result = guarded([sys.executable, str(root / 'annual_extended_baseline_wind_firststep_v1.py')], destination,
    timeout=budget['timeout_seconds'], memory_mib=budget['process_memory_mib'], reserve_mib=budget['reserve_mib'])
print(json.dumps(result), flush=True)
