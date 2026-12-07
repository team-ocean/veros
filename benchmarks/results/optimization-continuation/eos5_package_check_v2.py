"""Bounded isolated-package checks with a self-contained fixture."""
from pathlib import Path
import os,subprocess,json,time,traceback,hashlib
B=Path(__file__).resolve().parent;SP=B/'eos5-package-check-v2-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-package-check-v2-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',checks=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
try:
 for v in [SPEC['producer'],*SPEC['sources']]:assert ref(v['path'])==v
 root=Path(SPEC['worktree']);environment=dict(os.environ,PYTHONPATH=str(root),JAX_PLATFORMS='cpu',VEROS_DEVICE='cpu');python=SPEC['python'];commands=[['-m','flake8','--jobs','1','benchmarks/ad_demos/prepared_column_events.py','test/prepared_column_events_test.py'],['-m','pytest','-q','test/prepared_column_events_test.py','--backend','jax'],['-m','pytest','-q','test/prepared_column_events_test.py','--backend','numpy']]
 for i,args in enumerate(commands):
  save();p=subprocess.run([python,*args],cwd=root,env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=70);log=OUT/('check-'+str(i)+'.log');log.write_text(p.stdout);report['checks'].append(dict(command=args,returncode=p.returncode,log=ref(log)));save();assert p.returncode==0,p.stdout[-5000:]
 report.update(status='verified',self_contained_component_package_verified=True,scope='Onlyisolatedcomponent,compactindependentreferencefixture,focusedtestsandREADME. Newdomainvalidationandsharedcoefficienthelperretainfrozenactual-columnphysical/derivativecriteria. JAXtestsandNumPyskipbehaviorchecked;no broaderVerosstep/adoptionclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps(report))
if report['status']!='verified':raise SystemExit(1)
