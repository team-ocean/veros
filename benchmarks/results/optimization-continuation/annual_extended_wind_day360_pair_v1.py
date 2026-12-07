"""Compare two saved original-scale wind profiles through day 360."""
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np
ROOT=Path(__file__).resolve().parent
SPEC=json.loads((ROOT/'annual-extended-wind-day360-pair-v1-specification.json').read_text())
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
  with np.load(checked(source['native_perturbed_response']),allow_pickle=False) as a:
   assert np.array_equal(a['controls'],[0.,0.,3e-6 if sign=='plus' else -3e-6]);native_values.append(a['native_values'][:3,:60].astype(LD))
 with np.load(checked(SPEC['native_product']),allow_pickle=False) as a:tangent=a['tangent'][:3,:60].astype(LD).reshape(-1)
 with np.load(checked(SPEC['uncertainty']),allow_pickle=False) as a:chol=a['cholesky'][:180,:180].astype(LD)
 assert np.count_nonzero(np.triu(chol,1))==0 and np.all(np.diag(chol)>0)
 paired=((values[0]-values[1])/(2*LD('0.000003'))).reshape(-1)
 native_paired=((native_values[0]-native_values[1])/(2*LD('0.000003'))).reshape(-1)
 target, trial, old=solve(chol,tangent),solve(chol,paired),solve(chol,native_paired)
 for rhs,x in ((tangent,target),(paired,trial),(native_paired,old)):
  assert np.max(abs(chol@x-rhs))<=128*np.finfo(LD).eps*(np.max(abs(rhs))+180*np.max(abs(chol))*np.max(abs(x))+1)
 groups=[]
 for i in range(12):
  sl=slice(15*i,15*(i+1));norm=np.sqrt(np.sum(target[sl]**2,dtype=LD));error=np.sqrt(np.sum((trial[sl]-target[sl])**2,dtype=LD));old_error=np.sqrt(np.sum((old[sl]-target[sl])**2,dtype=LD));limit=LD('1e-8')+LD('.002')*norm
  groups.append(dict(group=i,native_norm=float(norm),reference_error=float(error),native_ordinary_error=float(old_error),tolerance=float(limit),passed=bool(error<=limit)))
 report.update(status='measured',groups=groups,all_twelve_pass=all(x['passed'] for x in groups),epsilon=3e-6,
  decision='This covers all twelve original profile groups at one original scale. It does not pass the adjacent-scale, annual Taylor or fitting gates; preserve native binary64 failures and arithmetic-scope limits.')
except Exception as error:report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START
out=ROOT/'annual-extended-wind-day360-pair-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report.get(k) for k in ('status','all_twelve_pass','error')}),flush=True)
