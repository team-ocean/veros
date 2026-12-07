"""Independently reconstruct the stopped revised-scale wind branch failure."""
import ast,copy,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;SPEC=json.loads((ROOT/'annual-extended-wind6-branch-failure-saved-v1-specification.json').read_text());LD=np.longdouble;START=time.perf_counter();report=dict(status='running',checks=0,model_calls=0,AD_calls=0,GPU_calls=0)
def checked(item):
 p=Path(item['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],str(p);return p
def check(x,name):
 report['checks']+=1;assert bool(x),name
try:
 parent=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text());check(parent['status']=='failed' and parent['native_calls_completed']==51,'stopped after day171');check(parent['first_baseline_branch_change']==dict(input_step=172,convection=0,ice=1),'recorded gate failure')
 predecessor=json.loads(checked(primary['predecessor_verification']).read_text());check(predecessor['status']=='verified' and predecessor['parent']==primary['predecessor'],'verified day120 input')
 baseline_audit=json.loads(checked(primary['baseline_reference_verification']).read_text());baseline=json.loads(checked(primary['baseline_reference']).read_text());check(baseline_audit['status']=='verified' and baseline_audit['parent']==primary['baseline_reference'],'verified baseline continuation')
 rows=[json.loads(x) for x in checked(SPEC['journal']).read_text().splitlines()];check([x['step'] for x in rows]==list(range(121,172)),'completed prior inputs');check(all(not any(x['baseline_branch_comparison'].values()) for x in rows),'no earlier recorded switch')
 original=json.loads(checked(primary['annual_parent']).read_text());settings=original['settings'];preflight=json.loads(checked(primary['preflight_verification']).read_text());source=checked(preflight['producer']);nodes=[copy.deepcopy(n) for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='predicates'];check(len(nodes)==1,'independent predicate source');scope=dict(np=np,LD=LD);exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(source),'exec'),scope)
 base_rows=[json.loads(x) for x in checked(baseline['journal']).read_text().splitlines()];base=next(x for x in base_rows if x['step']==172)
 with np.load(checked(parent['failed_current_carry']),allow_pickle=False) as actual,np.load(checked(parent['failed_prestep_predicates']),allow_pickle=False) as recorded,np.load(checked(base['branch_observations']),allow_pickle=False) as reference:
  predicates=scope['predicates'](actual,settings)
  for name,value in predicates.items():check(np.array_equal(value,recorded[name]),'independent saved predicate '+name)
  wet=actual['maskW'].copy();wet[:2]=wet[-2:]=False;wet[:,:2]=wet[:,-2:]=False;wet[...,-1]=False
  surface=actual['maskT'][...,-1].copy();surface[:2]=surface[-2:]=False;surface[:,:2]=surface[:,-2:]=False
  changes={};indexes={}
  for name,domain in (('convection',wet),('ice',surface)):
   x=predicates[name];y=np.unpackbits(reference[name],count=domain.size).reshape(domain.shape).astype(bool);points=np.argwhere((x!=y)&domain);changes[name]=len(points);indexes[name]=points.tolist()
  check(changes==dict(convection=0,ice=1),'independent baseline branch difference')
  check(indexes['ice']==[[14,6]],'first switch location')
  point=tuple(indexes['ice'][0]);tau=int(actual['tau']);temp=float(actual['temp'][point+(-1,tau)]);mask=bool(actual['maskT'][point+(-1,)])
  with np.load(checked(SPEC['native_minus10']),allow_pickle=False) as far,np.load(checked(SPEC['native_minus3']),allow_pickle=False) as near:
   fa=np.unpackbits(far['packed_ice_masks'][171],count=surface.size).reshape(surface.shape).astype(bool);na=np.unpackbits(near['packed_ice_masks'][171],count=surface.size).reshape(surface.shape).astype(bool);points=np.argwhere((fa!=na)&surface);check(points.tolist()==indexes['ice'],'previous -1e-5 switch at same cell and day')
  actual_ice=bool(predicates['ice'][point]);baseline_ice=bool(np.unpackbits(reference['ice'],count=surface.size).reshape(surface.shape)[point])
  report.update(status='verified',parent=SPEC['parent'],input_step=172,changes=changes,indices=indexes,actual_ice=actual_ice,baseline_ice=baseline_ice,temperature_C=temp,wet=mask,completed_prior_steps=len(rows),decision='The separately specified -6e-6 path fails its predeclared baseline ice-activity gate before step172, at the same recorded cell/day as the older -1e-5 mask change. The saved baseline retains only the daily predicate at this time, so this does not identify the continuous crossing mechanism or establish a neutral-slope diagnosis. Do not continue the unchanged revised case or alter the original failed Taylor gate.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;out=ROOT/'annual-extended-wind6-branch-failure-saved-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report.get(k) for k in ('status','checks','input_step','error')}),flush=True)
