from pathlib import Path
import os,sys
from benchmarks.ad_demos.baseline import guarded
script,output,timeout,memory=sys.argv[1:]
assert not Path(output).exists(),'Preserve earlier evidence'
os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[-2:]))
os.environ.update(PYTHONPATH=str(Path.cwd()),VEROS_USE_SPECIAL_TDMA='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',JAX_PLATFORMS='cpu',VEROS_ASSET_DIR=str(Path('.cache/optimization-debug/resume/assets').resolve()),JAX_COMPILATION_CACHE_DIR=str(Path('.cache/optimization-debug/resume/jax-cpu').resolve()))
report=guarded([sys.executable,script],Path(output),timeout=float(timeout),memory_mib=float(memory),reserve_mib=1500)
print(report.get('status'),report.get('resource_budget'),report.get('error'),flush=True)
