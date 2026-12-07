"""Bounded regressions for the explicit component-pooling geometry policy."""
import hashlib,json,time,traceback
from pathlib import Path
B=Path(__file__).resolve().parent;SP=B/'wet-component-policy-regressions-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'wet-component-policy-regressions-v1';OUT.mkdir(exist_ok=False);START=time.perf_counter();r=dict(status='running')
try:
 for i in S['sources']:
  assert hashlib.sha256(Path(i['path']).read_bytes()).hexdigest()==i['sha256']
 from benchmarks.ad_demos.baseline import configure
 configure('cpu')
 import pytest
 result=pytest.main(['test/wet_geometry_test.py','test/remapping_test.py','test/wgrid_remapping_test.py','--backend','jax','-q','--tb=short','--junitxml='+str(OUT/'junit.xml')])
 r.update(status='passed' if result==0 else 'failed',pytest_exit_code=int(result),specification=dict(path=str(SP),sha256=hashlib.sha256(SP.read_bytes()).hexdigest()))
except Exception as e:r.update(status='failed',error=str(e),traceback=traceback.format_exc())
r['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
if r['status']!='passed':raise SystemExit(1)
