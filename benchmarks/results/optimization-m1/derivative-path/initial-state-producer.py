import sys,hashlib
from pathlib import Path
import numpy as np
for frame in sys._current_frames().values():
 while frame:
  g=frame.f_globals
  if g.get('__file__')=='/tmp/veros_m1_long_ablation.py':
   initial=g['initial'];root=g['root'];path=root/'native-prepared-initial.npz'
   arrays={name:np.asarray(initial.variables.get(name)) for name in initial.variables.fields()}
   arrays.update(failure_code=np.asarray(initial.failure_code),failed_iteration=np.asarray(initial.failed_iteration))
   np.savez_compressed(path,**arrays)
   g['report']['native_prepared_initial_snapshot']=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),producer_source_snapshot=str(root/'initial-state-producer.py'),producer_source_sha256=hashlib.sha256(Path('/tmp/veros_save_initial_native_state.py').read_bytes()).hexdigest())
   g['save']()
   break
  frame=frame.f_back
