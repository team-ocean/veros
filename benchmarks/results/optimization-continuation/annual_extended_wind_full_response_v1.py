"""Evaluate original annual wind gates from independently verified saved paths."""
import hashlib,json,time,traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;SPEC=json.loads((ROOT/'annual-extended-wind-full-response-v1-specification.json').read_text());LD=np.longdouble;START=time.perf_counter();report=dict(status='running',model_calls=0,AD_calls=0,GPU_calls=0)
def checked(item):
 p=Path(item['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],str(p);return p
def solve(a,b):
 x=np.zeros(len(b),dtype=LD)
 for i in range(len(b)):x[i]=(b[i]-np.sum(a[i,:i]*x[:i],dtype=LD))/a[i,i]
 return x
def path_values(entries):
 values=[];changes=dict(convection=0,ice=0)
 for entry in entries:
  audit=json.loads(checked(entry['verification']).read_text());assert audit['status']=='verified' and audit['parent']==entry['parent']
  parent=json.loads(checked(entry['parent']).read_text());assert parent['status']=='measured'
  rows=[json.loads(x) for x in checked(parent['journal']).read_text().splitlines()];row=rows[-1];assert row['step']==entry['day']
  with np.load(checked(row['branch_observations']),allow_pickle=False) as a:
   assert a['observations'].dtype==np.dtype(LD);values.append(a['observations'].copy())
  if 'reused_day_one_branch_differences' in parent:
   for k in changes:changes[k]+=parent['reused_day_one_branch_differences'][k]
  for row in rows:
   if row.get('sampled_original_branch_comparison') is not None:
    for k in changes:changes[k]+=row['sampled_original_branch_comparison'][k]
 assert len(values)==3
 return np.stack(values),changes
def branch_sequence(entries, label=None):
 convection, ice = [], []
 for entry in entries:
  parent = json.loads(checked(entry['parent']).read_text())
  if label is not None and not convection:
   primary = json.loads(checked(parent['specification']).read_text()); first_report = json.loads(checked(primary['firststep_report']).read_text())
   first = next(item for item in first_report['cases'] if item['label'] == label)
   with np.load(checked(first['observations']), allow_pickle=False) as before:
    convection.append(np.packbits(before['convection'].ravel())); ice.append(np.packbits(before['ice'].ravel()))
  for line in checked(parent['journal']).read_text().splitlines():
   row = json.loads(line)
   with np.load(checked(row['branch_observations']), allow_pickle=False) as a:
    convection.append(a['convection'].copy()); ice.append(a['ice'].copy())
 assert len(convection) == len(ice) == 360
 return np.stack(convection), np.stack(ice)

try:
 baseline,_=path_values(SPEC['baseline']);pairs={}
 for name in ('plus3','minus3','plus1','minus1'):
  pairs[name]=path_values(SPEC[name])
 with np.load(checked(SPEC['native_product']),allow_pickle=False) as a:
  native_baseline=a['values'].copy();tangent=a['tangent'][:,:60].astype(LD).reshape(-1)
 assert np.allclose(baseline,native_baseline,rtol=1e-10,atol=1e-9)
 with np.load(checked(SPEC['uncertainty']),allow_pickle=False) as a:chol=a['cholesky'].astype(LD)
 assert chol.shape==(180,180) and np.count_nonzero(np.triu(chol,1))==0 and np.all(np.diag(chol)>0)
 target=solve(chol,tangent);samples=[]
 for name,epsilon in (('3',LD('0.000003')),('1',LD('0.000001'))):
  plus,plus_changes=pairs['plus'+name];minus,minus_changes=pairs['minus'+name]
  central=solve(chol,((plus[:,:60]-minus[:,:60])/(2*epsilon)).reshape(-1))
  rp=solve(chol,(plus[:,:60]-baseline[:,:60]).reshape(-1))-epsilon*target
  rm=solve(chol,(minus[:,:60]-baseline[:,:60]).reshape(-1))+epsilon*target
  groups=[]
  for i in range(12):
   sl=slice(i*15,(i+1)*15);norm=np.sqrt(np.sum(target[sl]**2,dtype=LD));error=np.sqrt(np.sum((central[sl]-target[sl])**2,dtype=LD));limit=LD('1e-8')+LD('.002')*norm
   groups.append(dict(group=i,native_norm=float(norm),reference_error=float(error),tolerance=float(limit),passed=bool(error<=limit)))
  remainder=max(np.sqrt(np.sum(rp*rp,dtype=LD)),np.sqrt(np.sum(rm*rm,dtype=LD)))
  samples.append(dict(epsilon=float(epsilon),groups=groups,all_groups_pass=all(x['passed'] for x in groups),remainder_norm=float(remainder),plus_branch_differences=plus_changes,minus_branch_differences=minus_changes))
 baseline_branches = branch_sequence(SPEC['baseline'])
 first_baseline = json.loads(checked(SPEC['baseline'][0]['parent']).read_text())
 with np.load(checked(first_baseline['initial']), allow_pickle=False) as a:
  wet = a['maskW'].copy(); wet[:2] = wet[-2:] = False; wet[:, :2] = wet[:, -2:] = False; wet[..., -1] = False
  surface = a['maskT'][..., -1].copy(); surface[:2] = surface[-2:] = False; surface[:, :2] = surface[:, -2:] = False
 perturbation_branches = {}
 for name, label in (('plus3','plus-3e-6'),('minus3','minus-3e-6'),('plus1','plus-1e-6'),('minus1','minus-1e-6')):
  perturb = branch_sequence(SPEC[name], label); counts = dict(convection=0, ice=0)
  for index in range(360):
   for key, slot, domain in (('convection', 0, wet), ('ice', 1, surface)):
    x = np.unpackbits(perturb[slot][index], count=domain.size).reshape(domain.shape).astype(bool)
    y = np.unpackbits(baseline_branches[slot][index], count=domain.size).reshape(domain.shape).astype(bool)
    counts[key] += int(np.count_nonzero((x != y) & domain))
  perturbation_branches[name] = counts
 first,last=samples;order=None if min(first['remainder_norm'],last['remainder_norm'])<=1e-10 else float(np.log(first['remainder_norm']/last['remainder_norm'])/np.log(3.))
 taylor=(order is not None and order>=1.7) or max(x['remainder_norm'] for x in samples)<=1e-10
 branches=all(not any(row[key].values()) for row in samples for key in ('plus_branch_differences','minus_branch_differences'))
 report.update(status='measured',samples=samples,taylor_order=order,taylor_passed=bool(taylor),all_group_scales_pass=all(x['all_groups_pass'] for x in samples),recorded_convection_ice_match=branches,perturbation_versus_baseline_branches=perturbation_branches,
  original_wind_criterion_passed=bool(taylor and all(x['all_groups_pass'] for x in samples)),
  native_baseline_maximum_difference=float(np.max(abs(baseline-native_baseline.astype(LD)))),
  decision='Original twelve-group and Taylor criteria evaluated on wider ordinary references against the native increment tangent. The reference arithmetic is separate from binary64 native support; neutral branch identity, actual full-objective reverse, useful-change screens and fitted-point checks remain separate. Preserve original binary64 failures and all path results.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;out=ROOT/'annual-extended-wind-full-response-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report.get(k) for k in ('status','original_wind_criterion_passed','taylor_order','error')}),flush=True)
