"""Saved checkpoint ice-boundary conditioning for a separately proposed wind scale."""
import hashlib,json,time,traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;SPEC=json.loads((ROOT/'annual-extended-wind-ice-margins-v2-specification.json').read_text());LD=np.longdouble;START=time.perf_counter();report=dict(status='running',model_calls=0,AD_calls=0,GPU_calls=0,checkpoints=[])
def checked(item):
 p=Path(item['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],str(p);return p
def by_day(entries):
 result={}
 for entry in entries:
  audit=json.loads(checked(entry['verification']).read_text());assert audit['status']=='verified' and audit['parent']==entry['parent']
  parent=json.loads(checked(entry['parent']).read_text());assert parent['status']=='measured'
  for ck in parent['checkpoints']:result[ck['step']]=ck['arrays']
 assert sorted(result)==list(range(30,361,30));return result
def boundaries(a):
 tau=int(a['tau']);time_value=LD(a['time'])%(360*86400);month=int(time_value//(30*86400));fraction=(time_value-month*30*86400)/LD(30*86400)
 monthly=lambda n:(1-fraction)*a[n][...,month].astype(LD)+fraction*a[n][...,(month+1)%12].astype(LD)
 temp=a['temp'][...,-1,tau].astype(LD);heat=monthly('qnet')+monthly('qnec')*(monthly('sst_clim')-temp)
 return temp+LD(1.8),heat
try:
 full=json.loads(checked(SPEC['full_wind_verification']).read_text());assert full['status']=='verified' and not full['original_wind_criterion_passed']
 measured=json.loads(checked(SPEC['full_wind_report']).read_text());assert full['parent']==SPEC['full_wind_report']
 paths={name:by_day(SPEC[name]) for name in ('baseline','plus3','minus3','plus1','minus1')}
 with np.load(checked(paths['baseline'][30]),allow_pickle=False) as a:
  wet=a['maskT'][...,-1].copy();wet[:2]=wet[-2:]=False;wet[:,:2]=wet[:,-2:]=False
 for day in sorted(paths['baseline']):
  fields={}
  for name in paths:
   with np.load(checked(paths[name][day]),allow_pickle=False) as a:fields[name]=boundaries(a)
  row=dict(day=day,predicates={})
  for slot,name in enumerate(('temperature_minus_freezing','raw_surface_heat')):
   base=fields['baseline'][slot];d3=(fields['plus3'][slot]-fields['minus3'][slot])/(2*LD('0.000003'));d1=(fields['plus1'][slot]-fields['minus1'][slot])/(2*LD('0.000001'))
   active=wet & (d3!=0) & np.isfinite(base) & np.isfinite(d3);radius=np.full(base.shape,np.inf,dtype=LD);np.divide(-base,d3,out=radius,where=active)
   index=np.unravel_index(np.argmin(abs(radius)),radius.shape);estimate=radius[index]
   row['predicates'][name]=dict(minimum_linear_delta=float(estimate),index=[int(value) for value in index],base_margin=float(base[index]),derivative_3e6=float(d3[index]),derivative_1e6=float(d1[index]),predicted_within_6e6=int(np.count_nonzero(active & (abs(radius)<=LD('0.000006')))))
  report['checkpoints'].append(row)
 with np.load(checked(SPEC['native_plus3']),allow_pickle=False) as near_plus, np.load(checked(SPEC['native_minus3']),allow_pickle=False) as near_minus, np.load(checked(SPEC['native_plus10']),allow_pickle=False) as far_plus, np.load(checked(SPEC['native_minus10']),allow_pickle=False) as far_minus:
  records=[]
  for sign,near,far in (('plus',near_plus,far_plus),('minus',near_minus,far_minus)):
   for step in range(360):
    x=np.unpackbits(near['packed_ice_masks'][step],count=wet.size).reshape(wet.shape).astype(bool);y=np.unpackbits(far['packed_ice_masks'][step],count=wet.size).reshape(wet.shape).astype(bool);different=np.argwhere((x!=y)&wet)
    if len(different):records.append(dict(sign=sign,input_step=step+1,count=len(different),indices=different.tolist()))
  report['native_1e5_vs_3e6_ice_changes']=records
 r3=measured['samples'][0]['remainder_norm'];r1=measured['samples'][1]['remainder_norm']
 report.update(status='measured',minimum_checkpoint_temperature_delta=min((x['predicates']['temperature_minus_freezing']['minimum_linear_delta'] for x in report['checkpoints']),key=abs),minimum_checkpoint_heat_delta=min((x['predicates']['raw_surface_heat']['minimum_linear_delta'] for x in report['checkpoints']),key=abs),conditional_quadratic_6e6_remainder=4*r3,observed_remainder_ratio=r3/r1,
  decision='Checkpoint-local linearized margins and archived native masks are diagnostics only. They do not bound unobserved intervening days, prove a 6e-6 smooth interval or change the original Taylor failure. Any wider-scale experiment needs its own frozen specification, actual branch checks and separate numerical admission.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;out=ROOT/'annual-extended-wind-ice-margins-v2.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report.get(k) for k in ('status','minimum_checkpoint_temperature_delta','minimum_checkpoint_heat_delta','error')}),flush=True)
