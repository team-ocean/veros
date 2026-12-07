"""Run analytical shared-face pressure tests under a host resource guard."""
import json, os, sys
from pathlib import Path
from benchmarks.ad_demos.baseline import guarded
os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
os.environ.update(PYTHONPATH=str(Path.cwd()),JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
p=Path('benchmarks/results/optimization-continuation/passage-pressure-analytical-tests.json')
assert not p.exists()
print(json.dumps(guarded([sys.executable,'-m','pytest','-q','-p','no:pytest_forked','--backend','jax','test/passage_pressure_test.py'],p,timeout=180,memory_mib=2000,reserve_mib=1500)))
