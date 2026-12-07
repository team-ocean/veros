from pathlib import Path
import os,sys
from benchmarks.ad_demos.baseline import guarded
root=Path('benchmarks/results/optimization-triage')
assert not (root/'incoming-secant.json').exists()
os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
os.environ.update(PYTHONPATH=str(Path.cwd()),VEROS_USE_SPECIAL_TDMA='1',
                  OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',JAX_PLATFORMS='cpu',
                  VEROS_ASSET_DIR=str(Path('.cache/optimization-debug/resume/assets').resolve()),
                  JAX_COMPILATION_CACHE_DIR=str(Path('.cache/optimization-debug/resume/jax-cpu').resolve()))
r=guarded([sys.executable,str(root/'secant_probe.py')],root/'incoming-secant.json',
          timeout=180,memory_mib=6500,reserve_mib=1500)
print(r.get('status'),r.get('resource_budget'),r.get('error'),flush=True)
