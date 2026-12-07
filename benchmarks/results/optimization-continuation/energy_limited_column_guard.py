"""Archive and validate the finite-reservoir prerequisite within its CPU budget."""
import hashlib,json,os,sys
from pathlib import Path
import subprocess
from benchmarks.ad_demos.baseline import guarded
root=Path(__file__).resolve().parent
output=root/'energy-limited-column-validation';output.mkdir(exist_ok=False)
def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
files=[Path('benchmarks/ad_demos/energy_limited_column.py'),Path('test/energy_limited_column_test.py')]
for p in files:(output/p.name).write_bytes(p.read_bytes())
spec=json.loads((root/'energy-limited-column-specification.json').read_text())
(output/'specification.json').write_text(json.dumps(dict(parent=ref(root/'energy-limited-column-specification.json'),current_sources=[ref(p) for p in files],runtime=sys.executable,prior_failure_retained=True),indent=2)+'\n')
os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:2]))
os.environ.update(PYTHONPATH=str(Path.cwd()),JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
for label,command in [('tests',[sys.executable,'-m','pytest','-q','-p','no:pytest_forked','test/energy_limited_column_test.py']),('cases',[sys.executable,'-m','benchmarks.ad_demos.energy_limited_column'])]:
 destination=output/(label+'.json')
 result=guarded(command,destination,timeout=120,memory_mib=1500,reserve_mib=1500)
 assert result.get('status') not in ('error','resource_stop'),result
 assert result.get('returncode',0)==0,result
 if label=='tests':assert '13 passed' in destination.with_suffix('.log').read_text()
 else:
  values=json.loads(destination.with_suffix('.log').read_text());(output/'measurements.json').write_text(json.dumps(values,indent=2)+'\n')
 print(label,json.dumps(result),flush=True)
(output/'result.json').write_text(json.dumps(dict(status='passed',producer=ref(__file__),specification=ref(output/'specification.json'),tests=ref(output/'tests.json'),test_log=ref(output/'tests.log'),measurements=ref(output/'measurements.json'),new_ocean_steps=0,production_change_adopted=False),indent=2)+'\n')
