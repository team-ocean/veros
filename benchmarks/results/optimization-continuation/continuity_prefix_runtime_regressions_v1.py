"""Check the focused continuity fix on old and current numerical runtimes."""
from pathlib import Path
import os,json,hashlib,subprocess,time,traceback,xml.etree.ElementTree as ET
B=Path(__file__).resolve().parent;SP=B/'continuity-prefix-runtime-regressions-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'continuity-prefix-runtime-regressions-v1-cpu';OUT.mkdir(exist_ok=False);start=time.perf_counter();report=dict(status='running',cases=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def save():report['seconds']=time.perf_counter()-start;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
try:
 assert ref(__file__)==S['producer']
 for v in S['sources']:assert ref(v['actual']['path'])==v['actual'] and ref(v['retained']['path'])==v['retained'] and v['actual']['sha256']==v['retained']['sha256']
 os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
 for group in S['groups']:
  label=group['label'];log=OUT/(label+'.log');xml=OUT/(label+'.xml');env=dict(os.environ,PYTHONPATH=S['worktree'],VEROS_USE_SPECIAL_TDMA='0',JAX_ENABLE_X64='1',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1');versions=subprocess.run([group['python'],'-c','import sys,jax,numpy,scipy,json;print(json.dumps(dict(python=sys.version,jax=jax.__version__,numpy=numpy.__version__,scipy=scipy.__version__)))'],env=env,capture_output=True,text=True,check=True);runtime=json.loads(versions.stdout.strip());command=[group['python'],'-m','pytest','--backend',group['backend'],'-q','-x',*S['tests'],'--junitxml='+str(xml)];result=subprocess.run(command,cwd=S['worktree'],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);log.write_text(result.stdout);stats={}
  if xml.exists():
   root=ET.parse(xml).getroot();suite=root if root.tag=='testsuite' else root.find('testsuite');stats={n:int(suite.attrib.get(n,0)) for n in ('tests','failures','errors','skipped')}
  report['cases'].append(dict(label=label,backend=group['backend'],runtime=runtime,returncode=result.returncode,statistics=stats,log=ref(log),junit=ref(xml) if xml.exists() else None));save();assert result.returncode==0,label
 report.update(status='verified',old_and_current_runtime_continuity_pressure_checks_verified=True,scope='Isolated repair worktree. Existing80digit/full/partial/stepped/Cartesian/spherical/volume/velocity-derivative and pressure-helper checks run unchanged under JAX0.6.2,currentJAX,andNumPy. No full ocean workflow or remote CIacceptance claim. Targetedfixprobe inherited no-source-change prose is superseded: only integrate_continuityarithmeticordering changed; source hashes and this specification are authoritative.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','old_and_current_runtime_continuity_pressure_checks_verified','cases','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
