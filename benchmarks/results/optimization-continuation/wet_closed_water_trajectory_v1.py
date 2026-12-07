"""Bounded tests for native closed-water geometry accounting."""
import hashlib,json,time,traceback
from pathlib import Path
B=Path(__file__).resolve().parent;SP=B/'wet-closed-water-trajectory-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'wet-closed-water-trajectory-v1';OUT.mkdir(exist_ok=False);START=time.perf_counter();r=dict(status='running',cases={})
def save():r['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(r,indent=2)+'\n')
class Capture:
 def pytest_runtest_logreport(self,report):
  if report.failed:r['cases'][report.nodeid]='failed';save()
  elif report.when=='call':r['cases'][report.nodeid]='passed' if report.passed else 'skipped';save()
try:
 for item in S['sources']:assert hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()==item['sha256']
 from benchmarks.ad_demos.baseline import configure
 configure('cpu')
 import pytest
 code=pytest.main(S['targets']+['--backend','jax','-q','--tb=short','--junitxml='+str(OUT/'junit.xml')],plugins=[Capture()])
 r.update(status='passed' if code==0 else 'failed',pytest_exit_code=int(code),specification=dict(path=str(SP),sha256=hashlib.sha256(SP.read_bytes()).hexdigest()))
except Exception as error:r.update(status='failed',error=str(error),traceback=traceback.format_exc())
finally:save()
print(json.dumps(r),flush=True)
if r['status']!='passed':raise SystemExit(1)
