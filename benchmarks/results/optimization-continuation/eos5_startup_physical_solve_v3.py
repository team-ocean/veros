"""Bounded public-response comparison with archived independent physical references."""
from pathlib import Path
import json,hashlib,os,subprocess,time,traceback
B=Path(__file__).resolve().parent;SP=B/'eos5-startup-physical-solve-v3-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-startup-physical-solve-v3-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',checks=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
try:
 for v in [SPEC['producer'],*SPEC['sources']]:assert ref(v['path'])==v
 root=Path(SPEC['worktree']);environment=dict(os.environ,PYTHONPATH=str(root),JAX_PLATFORMS='cpu',VEROS_DEVICE='cpu',VEROS_USE_SPECIAL_TDMA='1');commands=[(SPEC['python'],['-m','flake8','--jobs','1','benchmarks/ad_demos/prepared_column_startup.py','test/prepared_column_startup_test.py'],'1'),(SPEC['old_python'],['-m','pytest','-q','test/prepared_column_startup_test.py','--backend','jax'],'0'),(SPEC['python'],['-m','pytest','-q','test/prepared_column_startup_test.py','--backend','jax'],'0'),(SPEC['python'],['-m','pytest','-q','test/prepared_column_startup_test.py','--backend','jax'],'1'),(SPEC['python'],['-m','pytest','-q','test/prepared_column_startup_test.py','--backend','numpy'],'0')]
 for i,(python,args,special) in enumerate(commands):
  save();p=subprocess.run([python,*args],cwd=root,env=dict(environment,VEROS_USE_SPECIAL_TDMA=special),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=75);log=OUT/('check-'+str(i)+'.log');log.write_text(p.stdout);report['checks'].append(dict(python=python,command=args,special_TDMA=special,returncode=p.returncode,log=ref(log)));save();assert p.returncode==0,p.stdout[-7000:]
 report.update(status='verified',public_native_empty_startup_physical_solve_verified=True,scope='Publicempty-columnboundedphysicalmeansolve:independentlyauditedsignedcirculationfixtures,energy-invalidnear-rootregression,originalcombinedstartup/physicalbankandroot/worklimits. Currentcompiled/fallbackandoldJAXfallbackverified. Unsupportedincomingenergy/history/nonfloorviscosityrejected. NoAD/laterhistory/defaultpolicyclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps(report))
if report['status']!='verified':raise SystemExit(1)
