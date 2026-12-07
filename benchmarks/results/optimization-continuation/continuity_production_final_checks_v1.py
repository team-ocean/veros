"""Serialized native production continuity and pressure regressions."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time,traceback,xml.etree.ElementTree as ET
B=Path(__file__).resolve().parent;SP=B/'continuity-production-final-checks-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'continuity-production-final-checks-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',cases=[],model_call_count_instrumented=False)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
try:
 checked(SPEC['producer'])
 for item in SPEC['sources']:checked(item)
 for label,tests in SPEC['isolated_groups']:
  backend='jax'
  log=OUT/(label+'.log');xml=OUT/(label+'.xml');command=[sys.executable,'-m','pytest','-x','-q','--backend',backend,*tests,*(['--pyom2-lib',SPEC['pyom2_lib']] if label=='pyom-momentum' else []),'--junitxml='+str(xml)];env=dict(os.environ,JAX_PLATFORMS='cpu',JAX_ENABLE_X64='true',VEROS_USE_SPECIAL_TDMA='0',VEROS_DISKLESS_MODE='1',VEROS_LINEAR_SOLVER='scipy_jax' if backend=='jax' else 'scipy');env.pop('PYTHONPATH',None);env['LD_LIBRARY_PATH']=SPEC['runtime_library_path'];env.pop('JAX_ENABLE_X64',None)
  with log.open('w') as stream:result=subprocess.run(command,cwd=SPEC['worktree'],env=env,stdout=stream,stderr=subprocess.STDOUT)
  stats={}
  if xml.exists():
   root=ET.parse(xml).getroot();suite=root if root.tag=='testsuite' else root.find('testsuite');stats={n:int(suite.attrib.get(n,0)) for n in ('tests','failures','errors','skipped')}
  report['cases'].append(dict(label=label,backend=backend,command=command,returncode=result.returncode,statistics=stats,log=ref(log),junit=ref(xml) if xml.exists() else None));save();assert result.returncode==0,(backend,result.returncode)
 report.update(status='verified',default_environment_focused_regressions_verified=True,scope='Only the timed-out disk checkpoint case and previously unexecuted JAXPyOMmomentum comparisons,in separate fresh pytest processes. Disk group does not collect PyOMconftest and its global fork marker. Existing original assertions retained. Model call counts are not instrumented. No full-suite or remote CIclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','production_continuity_and_pressure_regressions_verified','cases','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
