"""Bounded public-response comparison with archived independent physical references."""
from pathlib import Path
import json,hashlib,os,subprocess,time,traceback
B=Path(__file__).resolve().parent;SP=B/'eos5-response-package-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-response-package-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',checks=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
try:
 for v in [SPEC['producer'],*SPEC['sources']]:assert ref(v['path'])==v
 root=Path(SPEC['worktree']);environment=dict(os.environ,PYTHONPATH=str(root),JAX_PLATFORMS='cpu',VEROS_DEVICE='cpu',VEROS_USE_SPECIAL_TDMA='1');commands=[['-m','flake8','--jobs','1','benchmarks/ad_demos/prepared_column_response.py','test/prepared_column_response_test.py'],['-m','pytest','-q','test/prepared_column_response_test.py','--backend','jax']]
 for i,args in enumerate(commands):
  save();p=subprocess.run([SPEC['python'],*args],cwd=root,env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=75);log=OUT/('check-'+str(i)+'.log');log.write_text(p.stdout);report['checks'].append(dict(command=args,returncode=p.returncode,log=ref(log)));save();assert p.returncode==0,p.stdout[-7000:]
 report.update(status='verified',public_physical_response_verified=True,scope='Same actual column/base+original four signedphysicalpoints,local28JVP implicitresponse,originalreference/work/FD/Taylor/predictioncriteria,unsupported-domain andcaprejection.No newphysicalcase/horizon/fullstep/globalclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps(report))
if report['status']!='verified':raise SystemExit(1)
