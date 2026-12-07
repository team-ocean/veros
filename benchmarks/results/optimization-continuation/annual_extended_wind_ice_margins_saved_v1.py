"""Independently reconstruct saved checkpoint ice-margin diagnostics."""
import hashlib,json,time,traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;SPEC=json.loads((ROOT/'annual-extended-wind-ice-margins-saved-v1-specification.json').read_text());LD=np.longdouble;START=time.perf_counter();report=dict(status='running',checks=0,model_calls=0,AD_calls=0,GPU_calls=0)
def checked(item):
 p=Path(item['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'];return p
def check(value,name):
 report['checks']+=1;assert bool(value),name
def checkpoints(entries):
 result={}
 for item in entries:
  v=json.loads(checked(item['verification']).read_text());check(v['status']=='verified' and v['parent']==item['parent'],'verified checkpoint lineage')
  p=json.loads(checked(item['parent']).read_text())
  for row in p['checkpoints']:result[row['step']]=row['arrays']
 check(sorted(result)==list(range(30,361,30)),'twelve checkpoint times');return result
def values(a):
 time_value=LD(a['time'])%(360*86400);m=int(time_value//(30*86400));r=(time_value-m*30*86400)/LD(30*86400)
 T=a['temp'][...,-1,int(a['tau'])].astype(LD);sst=a['sst_clim'][...,m].astype(LD)*(1-r)+a['sst_clim'][...,(m+1)%12].astype(LD)*r
 q=a['qnet'][...,m].astype(LD)*(1-r)+a['qnet'][...,(m+1)%12].astype(LD)*r
 c=a['qnec'][...,m].astype(LD)*(1-r)+a['qnec'][...,(m+1)%12].astype(LD)*r
 return T+LD(1.8),q+c*(sst-T)
try:
 parent=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(SPEC['primary_spec']).read_text());check(parent['status']=='measured','completed margin study')
 paths={name:checkpoints(primary[name]) for name in ('baseline','plus3','minus3','plus1','minus1')}
 with np.load(checked(paths['baseline'][30]),allow_pickle=False) as a:
  wet=a['maskT'][...,-1].copy();wet[:2]=wet[-2:]=False;wet[:,:2]=wet[:,-2:]=False
 for day in sorted(paths['baseline']):
  samples={}
  for name in paths:
   with np.load(checked(paths[name][day]),allow_pickle=False) as a:samples[name]=values(a)
  old=next(row for row in parent['checkpoints'] if row['day']==day)
  for slot,key in enumerate(('temperature_minus_freezing','raw_surface_heat')):
   base=samples['baseline'][slot];d3=(samples['plus3'][slot]-samples['minus3'][slot])/(2*LD('0.000003'));d1=(samples['plus1'][slot]-samples['minus1'][slot])/(2*LD('0.000001'))
   valid=wet & (d3!=0) & np.isfinite(base) & np.isfinite(d3);all_radius=np.where(valid,abs(np.divide(base,d3,out=np.zeros_like(base),where=valid)),np.inf);minimum=float(np.min(all_radius));prior=old['predicates'][key]
   check(abs(minimum-abs(prior['minimum_linear_delta']))<=1e-12*(1+minimum),'checkpoint minimum '+key)
   i=tuple(prior['index']);check(abs(float(d3[i])-prior['derivative_3e6'])<=1e-12*(1+abs(prior['derivative_3e6'])),'scale3 derivative');check(abs(float(d1[i])-prior['derivative_1e6'])<=1e-12*(1+abs(prior['derivative_1e6'])),'scale1 derivative')
   check(int(np.count_nonzero(valid&(all_radius<=LD('0.000006'))))==prior['predicted_within_6e6'],'proposed radius count')
 with np.load(checked(primary['native_plus3']),allow_pickle=False) as p3,np.load(checked(primary['native_minus3']),allow_pickle=False) as m3,np.load(checked(primary['native_plus10']),allow_pickle=False) as p10,np.load(checked(primary['native_minus10']),allow_pickle=False) as m10:
  records=[];packed=np.packbits(wet.ravel())
  for sign,near,far in (('plus',p3,p10),('minus',m3,m10)):
   for step in range(360):
    diff=np.bitwise_and(np.bitwise_xor(near['packed_ice_masks'][step],far['packed_ice_masks'][step]),packed);indexes=np.flatnonzero(np.unpackbits(diff,count=wet.size));
    if len(indexes):records.append(dict(sign=sign,input_step=step+1,count=len(indexes),indices=[[int(x) for x in np.unravel_index(int(i),wet.shape)] for i in indexes]))
  check(records==parent['native_1e5_vs_3e6_ice_changes'],'all native ice differences')
 measured=json.loads(checked(primary['full_wind_report']).read_text());ratio=measured['samples'][0]['remainder_norm']/measured['samples'][1]['remainder_norm'];check(abs(ratio-parent['observed_remainder_ratio'])<1e-12,'reported remainder ratio')
 report.update(status='verified',parent=SPEC['parent'],checkpoint_count=12,native_ice_changes=records,decision='Reconstruction validates sampled local margins and archived mask counts only. It cannot establish unsampled daily margins, neutral branch identity, or an accepted Taylor order. A wider-scale case requires separate admission; original failures remain.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;out=ROOT/'annual-extended-wind-ice-margins-saved-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report.get(k) for k in ('status','checks','error')}),flush=True)
