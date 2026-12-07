import sys,os,datetime,hashlib
from pathlib import Path
record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cpu_affinity=sorted(os.sched_getaffinity(0)),scope='Subsequent execution on two dedicated physical cores and their hardware threads.',source_snapshot='benchmarks/results/execution-affinity-intervention.py',source_sha256=hashlib.sha256(Path('/tmp/veros_record_execution_affinity.py').read_bytes()).hexdigest())
seen=set()
for frame in sys._current_frames().values():
 while frame:
  g=frame.f_globals
  if g.get('__file__') in ('/tmp/veros_m2_periodic_precision.py','/tmp/veros_m1_long_ablation.py') and id(g) not in seen:
   seen.add(id(g));g['report'].setdefault('execution_affinity_changes',[]).append(record);g['save']()
  if frame.f_code.co_name=='worker' and frame.f_code.co_filename.endswith('/benchmarks/ad_demos/__main__.py'):
   result=frame.f_locals.get('result')
   if result is not None and id(result) not in seen:
    seen.add(id(result));result.setdefault('execution_affinity_changes',[]).append(record);frame.f_locals['checkpoint_result']()
  frame=frame.f_back
