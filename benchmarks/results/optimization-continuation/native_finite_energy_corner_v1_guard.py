"""Serial CPU admission for missing native finite-bank endpoint."""
import json
import os
import sys
from pathlib import Path
import psutil
from benchmarks.ad_demos.baseline import guarded

root = Path(__file__).resolve().parent
spec = json.loads((root / 'native-finite-energy-corner-v1-specification.json').read_text())
budget = spec['budget']
assert psutil.virtual_memory().available / 2**20 >= budget['admission_available_mib']
for process in psutil.process_iter(['pid', 'name', 'cmdline']):
    if process.pid == os.getpid() or 'python' not in (process.info['name'] or '').lower():
        continue
    assert not any('optimization-continuation/' in arg and arg.endswith('.py')
                   for arg in process.info['cmdline'] or []), process.info
os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:budget['CPU_cores']]))
os.environ.update(PYTHONPATH=str(Path.cwd()), VEROS_USE_SPECIAL_TDMA='1',
                  OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MALLOC_ARENA_MAX='2')
destination = root / 'native-finite-energy-corner-v1-cpu-guard.json'
assert not destination.exists()
print(json.dumps(guarded([sys.executable, str(root / 'native_finite_energy_corner_v1.py')],
                        destination, timeout=budget['timeout_seconds'],
                        memory_mib=budget['process_memory_mib'],
                        reserve_mib=budget['available_reserve_mib'])), flush=True)
