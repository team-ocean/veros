"""Expected failing bound regression at an already saved half-step point."""
from pathlib import Path
import json,hashlib,os,subprocess,time
B=Path(__file__).resolve().parent;SP=B/'eos5-startup-roundoff-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'eos5-startup-roundoff-v1-cpu';OUT.mkdir(exist_ok=False)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
for v in [S['producer'],*S['sources']]:assert ref(v['path'])==v
p=subprocess.run([S['python'],'-m','pytest','-q','test/prepared_column_startup_test.py::test_startup_bound_covers_source_cancellation','--backend','jax'],cwd=S['worktree'],env=dict(os.environ,PYTHONPATH=S['worktree'],JAX_PLATFORMS='cpu',VEROS_USE_SPECIAL_TDMA='1'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=20);log=OUT/'regression.log';log.write_text(p.stdout);r=dict(status='verified' if p.returncode==1 and 'upper_energy' in p.stdout else 'failed',expected_regression_failure=p.returncode==1,returncode=p.returncode,log=ref(log),producer=ref(__file__),specification=ref(SP));(OUT/'result.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
