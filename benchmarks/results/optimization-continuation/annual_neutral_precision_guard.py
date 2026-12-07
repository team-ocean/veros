"""Bound the independent CPU arithmetic diagnostic."""
import json,os,sys
from pathlib import Path
from benchmarks.ad_demos.baseline import guarded
root=Path(__file__).resolve().parent;os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:2]));os.environ.update(PYTHONPATH=str(Path.cwd()),JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
p=root/'annual-neutral-precision-cpu-guard.json';assert not p.exists()
print(json.dumps(guarded([sys.executable,str(root/'annual_neutral_precision_probe.py')],p,timeout=120,memory_mib=512,reserve_mib=1500)),flush=True)
