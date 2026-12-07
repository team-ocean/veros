"""Compare two saved original-scale wind profiles through day 240."""
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np
ROOT=Path(__file__).resolve().parent
SPEC=json.loads((ROOT/'annual-extended-wind-day240-pair-1e6-v1-specification.json').read_text())
LD=np.longdouble;START=time.perf_counter();report=dict(status='running',model_calls=0,AD_calls=0,GPU_calls=0)
def checked(item):
 p=Path(item['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],str(p);return p
def solve(a,b):
 x=np.zeros(len(b),dtype=LD)
 for i in range(len(b)):x[i]=(b[i]-np.sum(a[i,:i]*x[:i],dtype=LD))/a[i,i]
 return x
try:
 values=[]; native_values=[]
 for sign in ('plus','minus'):
  sampled=[]
  for entry in SPEC[sign]:
   audit=json.loads(checked(entry['verification']).read_text());assert audit['status']=='verified' and audit['parent']==entry['parent']
   parent=json.loads(checked(entry['parent']).read_text());assert parent['status']=='measured'
   rows=[json.loads(x) for x in checked(parent['journal']).read_text().splitlines()];row=rows[-1];assert row['step']==entry['day']
   with np.load(checked(row['branch_observations']),allow_pickle=False) as a:sampled.append(a['observations'][:60].copy())
  values.append(np.stack(sampled))
  source=json.loads(checked(parent['specification']).read_text())
  native_parent=json.loads(checked(source['native_response_parent']).read_text())
  native_case=next(x for x in native_parent['evaluations'] if x['label']==f'increment-{sign}-1e-06')
  assert native_case['arrays']==source['native_perturbed_response'] and native_case['amplitude']==(1e-6 if sign=='plus' else -1e-6)
  with np.load(checked(source['native_perturbed_response']),allow_pickle=False) as a:native_values.append(a['values'][:2,:60].astype(LD))
 with np.load(checked(SPEC['native_product']),allow_pickle=False) as a:tangent=a['tangent'][:2,:60].astype(LD).reshape(-1)
 with np.load(checked(SPEC['uncertainty']),allow_pickle=False) as a:chol=a['cholesky'][:120,:120].astype(LD)
 assert np.count_nonzero(np.triu(chol,1))==0 and np.all(np.diag(chol)>0)
 paired=((values[0]-values[1])/(2*LD('0.000001'))).reshape(-1)
 native_paired=((native_values[0]-native_values[1])/(2*LD('0.000001'))).reshape(-1)
 target, trial, old=solve(chol,tangent),solve(chol,paired),solve(chol,native_paired)
 for rhs,x in ((tangent,target),(paired,trial),(native_paired,old)):
  assert np.max(abs(chol@x-rhs))<=128*np.finfo(LD).eps*(np.max(abs(rhs))+120*np.max(abs(chol))*np.max(abs(x))+1)
 groups=[]
 for i in range(8):
  sl=slice(15*i,15*(i+1));norm=np.sqrt(np.sum(target[sl]**2,dtype=LD));error=np.sqrt(np.sum((trial[sl]-target[sl])**2,dtype=LD));old_error=np.sqrt(np.sum((old[sl]-target[sl])**2,dtype=LD));limit=LD('1e-8')+LD('.002')*norm
  groups.append(dict(group=i,native_norm=float(norm),reference_error=float(error),native_ordinary_error=float(old_error),tolerance=float(limit),passed=bool(error<=limit)))
 report.update(status='measured',groups=groups,all_eight_pass=all(x['passed'] for x in groups),epsilon=1e-6,
  decision='This covers eight of twelve original profile groups at one original scale. It does not pass the adjacent-scale, day360, annual Taylor or fitting gates; preserve native binary64 failures and arithmetic-scope limits.')
except Exception as error:report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START
out=ROOT/'annual-extended-wind-day240-pair-1e6-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report.get(k) for k in ('status','all_eight_pass','error')}),flush=True)
