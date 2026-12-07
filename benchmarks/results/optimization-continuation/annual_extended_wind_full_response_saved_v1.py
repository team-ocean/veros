"""Independently reconstruct the saved full-year original wind response gates."""
import hashlib,json,time,traceback
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
ROOT=Path(__file__).resolve().parent;SPEC=json.loads((ROOT/'annual-extended-wind-full-response-saved-v1-specification.json').read_text());START=time.perf_counter();report=dict(status='running',checks=0,model_calls=0,AD_calls=0,GPU_calls=0)
def checked(item):
 p=Path(item['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],str(p);return p
def check(x,name):
 report['checks']+=1;assert bool(x),name
def path_values(entries):
 values=[];branches=dict(convection=0,ice=0)
 for entry in entries:
  audit=json.loads(checked(entry['verification']).read_text());check(audit['status']=='verified' and audit['parent']==entry['parent'],'verified path segment')
  parent=json.loads(checked(entry['parent']).read_text());check(parent['status']=='measured','completed path segment')
  rows=[json.loads(x) for x in checked(parent['journal']).read_text().splitlines()];check(rows[-1]['step']==entry['day'],'sample time')
  with np.load(checked(rows[-1]['branch_observations']),allow_pickle=False) as a:values.append(a['observations'].copy())
  if 'reused_day_one_branch_differences' in parent:
   for k in branches:branches[k]+=parent['reused_day_one_branch_differences'][k]
  for row in rows:
   if row.get('sampled_original_branch_comparison') is not None:
    for k in branches:branches[k]+=row['sampled_original_branch_comparison'][k]
 return np.stack(values),branches
def branches(entries,label=None):
 rows=[]
 for entry in entries:
  parent=json.loads(checked(entry['parent']).read_text())
  if label is not None and not rows:
   primary=json.loads(checked(parent['specification']).read_text());first_report=json.loads(checked(primary['firststep_report']).read_text());first=next(x for x in first_report['cases'] if x['label']==label)
   with np.load(checked(first['observations']),allow_pickle=False) as a:rows.append((np.packbits(a['convection'].ravel()),np.packbits(a['ice'].ravel())))
  for line in checked(parent['journal']).read_text().splitlines():
   row=json.loads(line)
   with np.load(checked(row['branch_observations']),allow_pickle=False) as a:rows.append((a['convection'].copy(),a['ice'].copy()))
 check(len(rows)==360,'complete branch chronology')
 return rows
try:
 parent=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(SPEC['primary_spec']).read_text());check(parent['status']=='measured','full response measured')
 baseline,_=path_values(primary['baseline']);pairs={name:path_values(primary[name]) for name in ('plus3','minus3','plus1','minus1')}
 with np.load(checked(primary['native_product']),allow_pickle=False) as a:native_baseline=a['values'];tangent=a['tangent'][:,:60].reshape(-1)
 check(np.allclose(baseline,native_baseline,rtol=1e-10,atol=1e-9),'native baseline criterion')
 with np.load(checked(primary['uncertainty']),allow_pickle=False) as a:chol=a['cholesky']
 target=solve_triangular(chol,tangent,lower=True);samples=[]
 for index,(tag,epsilon) in enumerate((('3',3e-6),('1',1e-6))):
  plus,pc=pairs['plus'+tag];minus,mc=pairs['minus'+tag];e=np.longdouble(str(epsilon))
  central=solve_triangular(chol,np.asarray(((plus[:,:60]-minus[:,:60])/(2*e)).reshape(-1),dtype=np.float64),lower=True)
  rp=solve_triangular(chol,np.asarray((plus[:,:60]-baseline[:,:60]).reshape(-1),dtype=np.float64),lower=True)-epsilon*target
  rm=solve_triangular(chol,np.asarray((minus[:,:60]-baseline[:,:60]).reshape(-1),dtype=np.float64),lower=True)+epsilon*target
  remainder=float(max(np.linalg.norm(rp),np.linalg.norm(rm)));old=parent['samples'][index];check(abs(remainder-old['remainder_norm'])<=1e-13,'independent Taylor remainder');check(pc==old['plus_branch_differences'] and mc==old['minus_branch_differences'],'archived activity counts');groups=[]
  for i in range(12):
   sl=slice(15*i,15*(i+1));norm=float(np.linalg.norm(target[sl]));error=float(np.linalg.norm(central[sl]-target[sl]));limit=1e-8+.002*norm;prior=old['groups'][i]
   check(abs(norm-prior['native_norm'])<=1e-12*(1+norm),'group norm');check(abs(error-prior['reference_error'])<=1e-12*(1+norm),'group error');check((error<=limit)==prior['passed'],'group classification');groups.append(error<=limit)
  samples.append(dict(epsilon=epsilon,remainder_norm=remainder,all_groups_pass=all(groups)))
 r0,r1=samples[0]['remainder_norm'],samples[1]['remainder_norm'];order=None if min(r0,r1)<=1e-10 else float(np.log(r0/r1)/np.log(3.));taylor=(order is not None and order>=1.7) or max(r0,r1)<=1e-10
 check(bool(taylor)==parent['taylor_passed'],'Taylor decision');resolved=bool(taylor and all(x['all_groups_pass'] for x in samples));check(resolved==parent['original_wind_criterion_passed'],'original full criterion')
 base_branches=branches(primary['baseline']);baseline_parent=json.loads(checked(primary['baseline'][0]['parent']).read_text())
 with np.load(checked(baseline_parent['initial']),allow_pickle=False) as a:
  wet=a['maskW'].copy();wet[:2]=wet[-2:]=False;wet[:,:2]=wet[:,-2:]=False;wet[...,-1]=False
  surface=a['maskT'][...,-1].copy();surface[:2]=surface[-2:]=False;surface[:,:2]=surface[:,-2:]=False
 domains=(np.packbits(wet.ravel()),np.packbits(surface.ravel()))
 for name,label in (('plus3','plus-3e-6'),('minus3','minus-3e-6'),('plus1','plus-1e-6'),('minus1','minus-1e-6')):
  actual=branches(primary[name],label);counts=[]
  for slot in (0,1):
   count=sum(int(np.unpackbits(np.bitwise_and(np.bitwise_xor(x[slot],y[slot]),domains[slot])).sum()) for x,y in zip(actual,base_branches));counts.append(count)
  check(dict(convection=counts[0],ice=counts[1])==parent['perturbation_versus_baseline_branches'][name],'perturbation branch counts '+name)
 report.update(status='verified',parent=SPEC['parent'],samples=samples,taylor_order=order,taylor_passed=bool(taylor),original_wind_criterion_passed=resolved,decision='Independent twelve-group and Taylor reconstruction on the wider ordinary reference only. Original native binary64 failures, neutral branch limits, full objective reverse, useful updates and fitted-point gates remain.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;out=ROOT/'annual-extended-wind-full-response-saved-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report.get(k) for k in ('status','checks','original_wind_criterion_passed','error')}),flush=True)
