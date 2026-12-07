"""Bounded native-package compatibility and independent-reference tests."""
from pathlib import Path
import json,hashlib,os,subprocess,time,traceback
B=Path(__file__).resolve().parent;SP=B/'eos5-native-package-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-native-package-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',checks=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
try:
 for v in [SPEC['producer'],*SPEC['sources']]:assert ref(v['path'])==v
 root=Path(SPEC['worktree']);environment=dict(os.environ,PYTHONPATH=str(root),JAX_PLATFORMS='cpu',VEROS_DEVICE='cpu');current=SPEC['python'];old=SPEC['old_python'];commands=[(current,['-m','flake8','--jobs','1','benchmarks/ad_demos/prepared_column_native.py','test/prepared_column_native_test.py'],'0'),(old,['-m','pytest','-q','test/prepared_column_native_test.py','--backend','jax'],'0'),(current,['-m','pytest','-q','test/prepared_column_native_test.py','--backend','jax'],'0'),(current,['-m','pytest','-q','test/prepared_column_native_test.py','--backend','jax'],'1'),(current,['-m','pytest','-q','test/prepared_column_events_test.py','test/prepared_column_native_test.py','--backend','numpy'],'0')]
 for i,(python,args,special) in enumerate(commands):
  save();p=subprocess.run([python,*args],cwd=root,env=dict(environment,VEROS_USE_SPECIAL_TDMA=special),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60);log=OUT/('check-'+str(i)+'.log');log.write_text(p.stdout);report['checks'].append(dict(python=python,command=args,special_TDMA=special,returncode=p.returncode,log=ref(log)));save();assert p.returncode==0,p.stdout[-6000:]
 report.update(status='verified',self_contained_native_preparation_package_verified=True,scope='Nativepreparationfollow-upwithcompactindependentvariationalfixture.OldJAX0.6.2fallback,currentJAX0.11.2fallbackandcompiledTDMA,NumPyskipbehaviorchecked. Originalroot/energy/moment/FD/transpose/Taylor/.01Jvariationcriteriaretained;noimplicitphysicalcontrol/fullVerosstepclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps(report))
if report['status']!='verified':raise SystemExit(1)
