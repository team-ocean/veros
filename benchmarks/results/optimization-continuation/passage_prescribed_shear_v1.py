"""Saved prescribed-density entrance transport and vertical projections."""
import hashlib,json,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'passage-prescribed-shear-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'passage-prescribed-shear-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
r=dict(status='running',checks=0,model_calls=0,AD_calls=0,GPU_calls=0,geometry_calls=0,samples=[])
def checked(i):
 p=Path(i['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==i['sha256'];return p
def load(i):
 with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(c,n):r['checks']+=1;assert bool(c),n
def near(a,b,n):
 a,b=np.asarray(a,dtype=LD),np.asarray(b,dtype=LD);check(np.all(abs(a-b)<=LD('1e-12')*(1+abs(b))),n)
def stats(u,area):
 east=np.sum(np.maximum(u,0)*area,dtype=LD)/1e6;west=np.sum(np.maximum(-u,0)*area,dtype=LD)/1e6;net=east-west;gross=east+west
 depth=area.sum(1);mean=np.sum(u*area,axis=1,dtype=LD)/np.where(depth>0,depth,1);shear=(u-mean[:,None])*(area>0)
 shear_pair=np.sum(abs(shear)*area,dtype=LD)/2e6
 near(np.sum(shear*area,axis=1),np.zeros_like(depth),'zero depth-integrated shear transport')
 near(min(east,west),(gross-abs(net))/2,'gross-net exact paired identity')
 return dict(east=east,west=west,net=net,paired=min(east,west),gross_half=gross/2,net_absolute_half=-abs(net)/2,shear_paired=shear_pair),mean,shear
def floats(d):return {k:float(v) for k,v in d.items()}
try:
 report=json.loads(checked(S['parent']).read_text());v=json.loads(checked(S['verification']).read_text());check(report['status']=='measured' and report['stage']=='complete' and v['status']=='verified','complete independently verified source run')
 rows=report['runs'];check([x['horizontal_refinement'] for x in rows]==[2,4],'original two resolutions')
 initial=[load(x['initial']) for x in rows];end=[load(x['endpoint']) for x in rows];face=[6*x['horizontal_refinement']+1 for x in rows];area=[a['dyt'][2:-2,None].astype(LD)*a['dzt'].astype(LD)*a['hfacU'][f,2:-2].astype(LD) for a,f in zip(initial,face)]
 near(initial[0]['dzt'],initial[1]['dzt'],'matched vertical widths');near(initial[0]['zt'],initial[1]['zt'],'matched vertical coordinates');near(initial[0]['xu'][face[0]],initial[1]['xu'][face[1]],'same physical entrance x');near(area[0],area[1].reshape(area[0].shape[0],2,area[0].shape[1]).sum(1),'identical aggregate occupied face area')
 archives=[np.load(checked(x['work_velocity_archive']),allow_pickle=False) for x in rows]
 for index in range(192):
  native=[z[f'u-{index:03d}'] for z in archives];sections=[a[f,2:-2].astype(LD) for a,f in zip(native,face)]
  data=[stats(u,a) for u,a in zip(sections,area)];summary=[x[0] for x in data]
  for j in range(2):near([summary[j][n] for n in ('east','west','net','paired')],rows[j]['samples'][index]['flow_sv'][:4],'streamed transport agrees with verified record')
  fine=(sections[1]*area[1]).reshape(area[0].shape[0],2,area[0].shape[1]).sum(1)/np.where(area[0]>0,area[0],1)
  delta=sections[0]-fine;weight=area[0];depth=weight.sum(1);mean=(delta*weight).sum(1)/np.where(depth>0,depth,1);shear=delta-mean[:,None]
  squared=np.sum(weight*delta**2,dtype=LD);barotropic=np.sum(weight*mean[:,None]**2,dtype=LD);baroclinic=np.sum(weight*shear**2,dtype=LD);cross=2*np.sum(weight*mean[:,None]*shear,dtype=LD)
  near(squared,barotropic+baroclinic,'orthogonal weighted mismatch identity');near(cross,0,'orthogonal projection cross term')
  d={n:summary[0][n]-summary[1][n] for n in summary[0]};near(d['paired'],d['gross_half']+d['net_absolute_half'],'between-grid gross-net mismatch identity')
  errors={n:float(abs(d[n]/summary[1][n])) if abs(summary[1][n])>1e-12 else None for n in ('paired','shear_paired')}
  r['samples'].append(dict(step=index+1,seconds=(index+1)*75,coarse=floats(summary[0]),fine=floats(summary[1]),difference=floats(d),relative_errors=errors,weighted_velocity_squared_mismatch=float(squared),barotropic_squared_mismatch=float(barotropic),vertical_shear_squared_mismatch=float(baroclinic),vertical_shear_squared_fraction=float(baroclinic/squared) if squared else None))
 for j in range(2):check(np.array_equal(native[j],end[j]['u'][...,int(end[j]['tau'])]),'terminal streamed full velocity exact')
 for z in archives:z.close()
 last=r['samples'][-1];endpoint_error=last['relative_errors']['shear_paired'];net_only_excluded=last['difference']['net_absolute_half']*last['difference']['paired']<0
 r.update(status='verified_saved_transport_projection',endpoint=last,net_storage_term_alone_excluded=bool(net_only_excluded),depth_mean_removed_ten_percent_screen=bool(endpoint_error<=.1),original_spatial_screen_passed=False,parent=S['parent'],verification=S['verification'],specification=dict(path=str(SP),sha256=hashlib.sha256(SP.read_bytes()).hexdigest()),scope='Saved prescribed-density momentum diagnostic only. Exact gross/net paired-flux decomposition, per-y depth-mean removal and orthogonal weighted velocity discrepancy after area-preserving y restriction. Projection is a diagnostic, not a new trajectory or proof of a unique force mechanism. No original criterion or physical/energetic adoption changes.')
except Exception as e:r.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
r['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:r.get(k) for k in ('status','checks','seconds','net_storage_term_alone_excluded','depth_mean_removed_ten_percent_screen','error')}),flush=True)
if r['status']!='verified_saved_transport_projection':raise SystemExit(1)
