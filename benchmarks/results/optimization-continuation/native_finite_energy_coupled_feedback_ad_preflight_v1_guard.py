"""Serialize and guard the frozen native hourly boundary campaign."""
import hashlib
import json
import os
from pathlib import Path
import sys
import psutil
from benchmarks.ad_demos.baseline import guarded

root=Path(__file__).resolve().parent
spec=json.loads((root/'native-finite-energy-coupled-feedback-ad-preflight-v1-specification.json').read_text())
budget=spec['budget']
destination=root/'native-finite-energy-coupled-feedback-ad-preflight-v1-cpu-guard.json'
assert not destination.exists() and not (root/'native-finite-energy-coupled-feedback-ad-preflight-v1-cpu').exists()
for item in (spec['producer'],spec['guard']):
    assert hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()==item['sha256']
assert psutil.virtual_memory().available/2**20>=budget['admission_available_mib']
for process in psutil.process_iter(['pid','name','cmdline']):
    if process.pid==os.getpid() or 'python' not in (process.info['name'] or '').lower():continue
    assert not any('optimization-continuation/' in part and part.endswith('.py') for part in process.info['cmdline'] or []),process.info
os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:budget['CPU_cores']]))
os.environ.update(PYTHONPATH=str(Path.cwd()),VEROS_USE_SPECIAL_TDMA='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MALLOC_ARENA_MAX='2',JAX_PLATFORMS='cpu')
result=guarded([sys.executable,spec['producer']['path']],destination,timeout=budget['timeout_seconds'],memory_mib=budget['process_memory_mib'],reserve_mib=budget['available_reserve_mib'])
print(json.dumps(result),flush=True)
