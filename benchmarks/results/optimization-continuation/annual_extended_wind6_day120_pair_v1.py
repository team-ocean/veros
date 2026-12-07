"""Evaluate a separately specified wind scale at the first observation time."""
import hashlib,json,time,traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;SPEC=json.loads((ROOT/'annual-extended-wind6-day120-pair-v1-specification.json').read_text());LD=np.longdouble;START=time.perf_counter();report=dict(status='running',model_calls=0,AD_calls=0,GPU_calls=0)
def checked(item):
 p=Path(item['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'];return p
def solve(a,b):
 x=np.zeros(len(b),dtype=LD)
 for i in range(len(b)):x[i]=(b[i]-np.sum(a[i,:i]*x[:i],dtype=LD))/a[i,i]
 return x
try:
 values=[]
 for sign in ('plus','minus'):
  entry=SPEC[sign];audit=json.loads(checked(entry['verification']).read_text());assert audit['status']=='verified' and audit['parent']==entry['parent'];parent=json.loads(checked(entry['parent']).read_text());assert parent['status']=='measured';primary=json.loads(checked(parent['specification']).read_text());assert primary['resume_checkpoint']==SPEC[sign]['resume_checkpoint'];first=json.loads(checked(primary['firststep_report']).read_text());case=next(x for x in first['cases'] if x['label']==sign+'-6e-6');assert case['endpoint']==primary['resume_checkpoint'] and case['amplitude']==(6e-6 if sign=='plus' else -6e-6)
  rows=[json.loads(x) for x in checked(parent['journal']).read_text().splitlines()];assert rows[-1]['step']==120
  with np.load(checked(rows[-1]['branch_observations']),allow_pickle=False) as a:values.append(a['observations'][:60].copy())
 with np.load(checked(SPEC['native_product']),allow_pickle=False) as a:tangent=a['tangent'][0,:60].astype(LD)
 with np.load(checked(SPEC['uncertainty']),allow_pickle=False) as a:chol=a['cholesky'][:60,:60].astype(LD)
 assert np.all(np.diag(chol)>0) and not np.any(np.triu(chol,1));target=solve(chol,tangent);trial=solve(chol,(values[0]-values[1])/(2*LD('0.000006')));groups=[]
 for i in range(4):
  sl=slice(15*i,15*(i+1));norm=np.sqrt(np.sum(target[sl]**2,dtype=LD));error=np.sqrt(np.sum((trial[sl]-target[sl])**2,dtype=LD));limit=LD('1e-8')+LD('.002')*norm
  groups.append(dict(group=i,native_norm=float(norm),reference_error=float(error),tolerance=float(limit),passed=bool(error<=limit)))
 report.update(status='measured',groups=groups,all_four_pass=all(x['passed'] for x in groups),epsilon=6e-6,
  decision='This separate revised-scale case covers four groups at day120 only. The original ±3e-6/±1e-6 Taylor failure remains; this does not pass a full-year or fitting gate.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;out=ROOT/'annual-extended-wind6-day120-pair-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report.get(k) for k in ('status','all_four_pass','error')}),flush=True)
