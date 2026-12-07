"""Supported-runtime acceptance of the explicit experimental history convention."""
from pathlib import Path
import json,hashlib,os,subprocess,time,traceback
B=Path(__file__).resolve().parent;SP=B/'eos5-floored-history-package-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-floored-history-package-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',checks=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
try:
 for v in [SPEC['producer'],*SPEC['sources']]:assert ref(v['path'])==v
 root=Path(SPEC['worktree']);environment=dict(os.environ,PYTHONPATH=str(root),JAX_PLATFORMS='cpu',VEROS_DEVICE='cpu');target=['test/prepared_column_events_test.py','test/prepared_column_floored_history_test.py'];all_tests=target+['test/prepared_column_native_test.py','test/prepared_column_response_test.py','test/prepared_column_energy_test.py','test/prepared_column_startup_test.py'];commands=[(SPEC['python'],['-m','flake8','--jobs','1','benchmarks/ad_demos/prepared_column_events.py','test/prepared_column_floored_history_test.py'],'0')]
 for python,special,tests in [(SPEC['old_python'],'0',target),(SPEC['python'],'0',target),(SPEC['python'],'1',all_tests)]:
  commands.append((python,['-m','pytest','-q',*tests,'--backend','jax'],special));commands.append((python,[SPEC['default_comparison']['path'],SPEC['legacy_native_source']['path']],special))
 commands.append((SPEC['python'],['-m','pytest','-q',*all_tests,'--backend','numpy'],'0'))
 for i,(python,args,special) in enumerate(commands):
  report['stage']='check-'+str(i);save();result=subprocess.run([python,*args],cwd=root,env=dict(environment,VEROS_USE_SPECIAL_TDMA=special),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=SPEC['budget']['per_subprocess_seconds']);log=OUT/('check-'+str(i)+'.log');log.write_text(result.stdout);report['checks'].append(dict(python=python,command=args,special_TDMA=special,returncode=result.returncode,log=ref(log)));save();assert result.returncode==0,result.stdout[-9000:]
 report.update(status='verified',stage='complete',public_floored_history_candidate_verified=True,default_native_outputs_bitwise_preserved=True,scope='Explicitexperimentalhistory-conventionchoicewithsamecertifiedeventalgorithm. Actualactive/fresh-positivecolumnindependentmoments,incoming-energyvariationandanalyticbelow-floorintermediate-Prforward/reversederivativespassonold/currentJAXvariants. Existingnativeoutputsbitwiseunchangedatthesavedbase/negativepoint;allcurrentpubliccompositionfixturespass. Notdefaultphysicsadoption,wholeVerosstep/globalorbroaderphysicalsupport.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','public_floored_history_candidate_verified','default_native_outputs_bitwise_preserved','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
