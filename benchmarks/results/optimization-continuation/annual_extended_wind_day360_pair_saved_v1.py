"""Independently verify saved wind profile comparisons through day 360."""
import hashlib,json,time,traceback
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
ROOT=Path(__file__).resolve().parent;SPEC=json.loads((ROOT/'annual-extended-wind-day360-pair-saved-v1-specification.json').read_text());START=time.perf_counter();report=dict(status='running',checks=0,model_calls=0,AD_calls=0,GPU_calls=0)
def checked(item):
 p=Path(item['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'];return p
def check(x,name):
 report['checks']+=1;assert bool(x),name
try:
 parent=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(SPEC['primary_spec']).read_text());check(parent['status']=='measured' and parent['epsilon']==3e-6,'completed pair')
 values=[]
 for sign in ('plus','minus'):
  obs=[]
  for entry in primary[sign]:
   audit=json.loads(checked(entry['verification']).read_text());check(audit['status']=='verified' and audit['parent']==entry['parent'],'verified segment')
   data=json.loads(checked(entry['parent']).read_text());rows=[json.loads(x) for x in checked(data['journal']).read_text().splitlines()];check(rows[-1]['step']==entry['day'],'observation time')
   with np.load(checked(rows[-1]['branch_observations']),allow_pickle=False) as a:obs.append(a['observations'][:60].copy())
  values.append(np.stack(obs))
 with np.load(checked(primary['native_product']),allow_pickle=False) as a:tangent=a['tangent'][:3,:60].reshape(-1)
 with np.load(checked(primary['uncertainty']),allow_pickle=False) as a:chol=a['cholesky'][:180,:180]
 centered=np.asarray(((values[0]-values[1])/(2*np.longdouble('0.000003'))).reshape(-1),dtype=np.float64)
 actual=solve_triangular(chol,centered,lower=True);target=solve_triangular(chol,tangent,lower=True);groups=[]
 for i in range(12):
  sl=slice(15*i,15*(i+1));norm=float(np.linalg.norm(target[sl]));error=float(np.linalg.norm(actual[sl]-target[sl]));limit=1e-8+.002*norm;old=parent['groups'][i]
  check(abs(norm-old['native_norm'])<=1e-12*(1+norm),'native group norm');check(abs(error-old['reference_error'])<=1e-12*(1+norm),'extended group error');check((error<=limit)==old['passed'],'group criterion')
  groups.append(dict(group=i,norm=norm,error=error,tolerance=limit,passed=error<=limit))
 check(all(x['passed'] for x in groups)==parent['all_twelve_pass'],'group classification')
 report.update(status='verified',parent=SPEC['parent'],groups=groups,all_twelve_pass=all(x['passed'] for x in groups),decision='All twelve original profile groups through day360 at one original scale only. The second scale, remaining annual groups, Taylor test and fitting gates remain open.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;out=ROOT/'annual-extended-wind-day360-pair-saved-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report.get(k) for k in ('status','checks','all_twelve_pass','error')}),flush=True)
