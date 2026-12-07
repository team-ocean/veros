"""Independently verify the saved day-120 wind-pair group comparison."""
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np
from scipy.linalg import solve_triangular
ROOT=Path(__file__).resolve().parent
SPEC=json.loads((ROOT/'annual-extended-wind6-day120-pair-saved-v1-specification.json').read_text())
START=time.perf_counter(); report=dict(status='running', checks=0, model_calls=0, AD_calls=0, GPU_calls=0)
def checked(item):
 p=Path(item['path']); assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],str(p); return p
def check(value,name):
 report['checks']+=1; assert bool(value),name
try:
 parent=json.loads(checked(SPEC['parent']).read_text()); primary=json.loads(checked(SPEC['primary_spec']).read_text())
 check(parent['status']=='measured' and parent['epsilon']==6e-6, 'completed original-scale comparison')
 observations=[]
 for sign in ('plus','minus'):
  entry=primary[sign];verification,source=entry['verification'],entry['parent']
  audit=json.loads(checked(verification).read_text());check(audit['status']=='verified' and audit['parent']==source,'verified revised-scale wind prefix')
  data=json.loads(checked(source).read_text());rows=[json.loads(x) for x in checked(data['journal']).read_text().splitlines()]
  check(rows[-1]['step']==120,'day120 terminal observation')
  with np.load(checked(rows[-1]['branch_observations']),allow_pickle=False) as a:observations.append(a['observations'].copy())
 with np.load(checked(primary['native_product']),allow_pickle=False) as a: tangent=a['tangent'][0,:60]
 with np.load(checked(primary['uncertainty']),allow_pickle=False) as a: chol=a['cholesky'][:60,:60]
 # Preserve extended subtraction; use an independently implemented float64 triangular solve.
 centered=np.asarray((observations[0][:60]-observations[1][:60])/(2*np.longdouble('0.000006')),dtype=np.float64)
 actual=solve_triangular(chol,centered,lower=True);target=solve_triangular(chol,tangent,lower=True)
 groups=[]
 for i in range(4):
  v=slice(i*15,(i+1)*15);norm=float(np.linalg.norm(target[v]));error=float(np.linalg.norm(actual[v]-target[v]));limit=1e-8+.002*norm;old=parent['groups'][i]
  check(abs(norm-old['native_norm'])<=1e-12*(1+norm),'native group norm')
  check(abs(error-old['reference_error'])<=1e-12*(1+norm),'extended group error')
  check((error<=limit)==old['passed'],'unchanged group classification')
  groups.append(dict(group=i,norm=norm,error=error,tolerance=limit,passed=error<=limit))
 check(all(x['passed'] for x in groups)==parent['all_four_pass'],'all group classification')
 report.update(status='verified',parent=SPEC['parent'],groups=groups,all_four_pass=all(x['passed'] for x in groups),decision='Independent check covers only four day-120 profile groups at the one original revised ±6e-6 scale. Full annual derivative, second scale, Taylor and fit gates remain open.')
except Exception as error: report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START
out=ROOT/'annual-extended-wind6-day120-pair-saved-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report.get(k) for k in ('status','checks','all_four_pass','error')}),flush=True)
