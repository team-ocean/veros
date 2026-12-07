import sys,fcntl,hashlib
from pathlib import Path
for frame in sys._current_frames().values():
 while frame:
  g=frame.f_globals
  if g.get('__file__')=='/tmp/veros_m2_equilibrium_queue.py':
   original_guarded=g['guarded'];original_write=g['write_result']
   def locked_guarded(*args,**kwargs):
    with open('/tmp/veros-milestone-heavy.lock','a') as lock:
     fcntl.flock(lock,fcntl.LOCK_EX)
     return original_guarded(*args,**kwargs)
   def scheduled_write(path,payload):
    payload['resource_scheduling']=dict(policy='Subsequent large workers use an exclusive shared lock.',source_snapshot='benchmarks/results/optimization-m2/current-verification/queue-lock-intervention.py',source_sha256=hashlib.sha256(Path('/tmp/veros_lock_equilibrium_queue.py').read_bytes()).hexdigest())
    return original_write(path,payload)
   g['guarded']=locked_guarded;g['write_result']=scheduled_write
   break
  frame=frame.f_back
