"""Bound zero-model original GPU coefficient recovery."""

import json
import os
from pathlib import Path
import sys
import psutil
from benchmarks.ad_demos.baseline import guarded

root = Path(__file__).resolve().parent
spec = json.loads((root / 'annual-original-gpu-operator-recovery-v2-specification.json').read_text())
budget = spec['budget']
destination = root / 'annual-original-gpu-operator-recovery-v2-gpu-guard.json'
assert not destination.exists() and not (root / 'annual-original-gpu-operator-recovery-v2-gpu').exists()
assert psutil.virtual_memory().available / 2**20 >= budget['process_memory_mib'] + budget['reserve_mib']
overlap = []
for process in psutil.process_iter(['pid', 'name', 'cmdline']):
    if process.pid == os.getpid() or 'python' not in (process.info['name'] or '').lower():
        continue
    if any(str(root) in item and item.endswith('.py') for item in (process.info['cmdline'] or [])):
        overlap.append(process.pid)
assert not overlap, dict(overlapping_numerical_processes=overlap)
os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
os.environ.update(PYTHONPATH=str(Path.cwd()), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                  XLA_PYTHON_CLIENT_PREALLOCATE='false')
result = guarded([sys.executable, str(root / 'annual_original_gpu_operator_recovery_v2.py')], destination,
    timeout=budget['timeout_seconds'], memory_mib=budget['process_memory_mib'], reserve_mib=budget['reserve_mib'])
print(json.dumps(result), flush=True)
