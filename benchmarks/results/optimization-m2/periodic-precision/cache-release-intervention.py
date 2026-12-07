import sys,hashlib,datetime,gc,ctypes
from pathlib import Path
import jax
jax.clear_caches();gc.collect();ctypes.CDLL(None).malloc_trim(0)
seen=set()
for frame in sys._current_frames().values():
 while frame:
  g=frame.f_globals
  if g.get('__file__')=='/tmp/veros_m2_periodic_precision.py' and id(g) not in seen:
   seen.add(id(g));g['report'].setdefault('runtime_interventions',[]).append(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='Release compiled adjoint executables after the completed VJP and before the remaining forward finite differences.',source_snapshot='benchmarks/results/optimization-m2/periodic-precision/cache-release-intervention.py',source_sha256=hashlib.sha256(Path('/tmp/veros_periodic_release_adjoint.py').read_bytes()).hexdigest()));g['save']()
  frame=frame.f_back
