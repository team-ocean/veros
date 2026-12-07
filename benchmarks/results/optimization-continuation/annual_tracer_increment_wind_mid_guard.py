"""Serial resource admission for the annual independent pressure oracle."""
import json,os,subprocess,sys
from pathlib import Path
import psutil
from benchmarks.ad_demos.baseline import guarded
root=Path(__file__).resolve().parent;spec=json.loads((root/'annual-tracer-increment-wind-mid-specification.json').read_text())
assert psutil.virtual_memory().available/2**20>=5500
assert int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())>=7000
for p in psutil.process_iter(['pid','name','cmdline']):
 if p.pid==os.getpid() or 'python' not in (p.info['name'] or '').lower():continue
 assert not any('optimization-continuation/' in arg and arg.endswith('.py') for arg in p.info['cmdline'] or []),p.info
os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
os.environ.update(PYTHONPATH=str(Path.cwd()),VEROS_USE_SPECIAL_TDMA='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MALLOC_ARENA_MAX='2',MALLOC_TRIM_THRESHOLD_='65536',VEROS_ASSET_DIR=str(Path('.cache/optimization-debug/resume/assets').resolve()),JAX_COMPILATION_CACHE_DIR=str(Path('.cache/optimization-debug/resume/jax-gpu').resolve()))
destination=root/'annual-tracer-increment-wind-mid-gpu-guard.json';assert not destination.exists()
print(json.dumps(guarded([sys.executable,str(root/'annual_tracer_increment_wind_mid.py')],destination,timeout=240,memory_mib=4000,reserve_mib=1500)),flush=True)
