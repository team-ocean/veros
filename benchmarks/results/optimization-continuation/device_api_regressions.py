"""Run public compiler-option and default-path regressions serially."""
from pathlib import Path
import os, subprocess, sys
root = Path(__file__).resolve().parent
base = root / 'device-api-regression-artifacts'
assert not base.exists()
cases = [
 ('support', ['-m','pytest','-q','--backend','numpy','test/ad_provenance_test.py','test/ad_triage_test.py','test/passage_preflight_test.py','test/passage_forward_test.py']),
 ('checkpoint', ['-m','pytest','-q','--backend','jax','test/checkpointing_test.py','-k','not veros_checkpointed_gradient and not long_mixed_replay']),
 ('native', ['-m','pytest','-q','--backend','jax','--basetemp',str(base),'test/native_reverse_regression_test.py']),
]
for name, args in cases:
 environment = dict(os.environ, JAX_PLATFORMS='cpu', VEROS_RUN_GLOBAL_NATIVE_REVERSE='1')
 path = root / ('device-api-' + name + '-regressions.log')
 assert not path.exists()
 with path.open('w') as output:
  result = subprocess.run([sys.executable,*args],env=environment,stdout=output,stderr=subprocess.STDOUT)
 print(name,result.returncode,path.read_text()[-1200:],flush=True)
 assert result.returncode == 0, name
