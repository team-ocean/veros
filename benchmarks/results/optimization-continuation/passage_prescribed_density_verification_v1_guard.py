"""Guard the saved-array prescribed-density verification."""

import hashlib
import json
import os
from pathlib import Path
import sys

import psutil
from benchmarks.ad_demos.baseline import guarded

root = Path(__file__).resolve().parent
spec_path = root / 'passage-prescribed-density-verification-specification-v1.json'
spec = json.loads(spec_path.read_text())
budget = spec['budget']
destination = root / 'passage-prescribed-density-verification-v1-guard.json'
assert not destination.exists()
assert not (root / 'passage-prescribed-density-verification-v1.json').exists()
for item in (spec['producer'], spec['guard']):
    assert hashlib.sha256(Path(item['path']).read_bytes()).hexdigest() == item['sha256']
assert psutil.virtual_memory().available / 2**20 >= budget['process_memory_mib'] + budget['reserve_mib']
os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:2]))
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MALLOC_ARENA_MAX='2', JAX_PLATFORMS='cpu')
result = guarded([sys.executable, spec['producer']['path']], destination,
    timeout=budget['timeout_seconds'], memory_mib=budget['process_memory_mib'], reserve_mib=budget['reserve_mib'])
print(json.dumps(result), flush=True)
