"""Independent component inventory audit of the retained geometry event."""
import hashlib,json,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'wet-component-pooling-saved-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'wet-component-pooling-saved-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
report=dict(status='running',checks=0,model_calls=0,geometry_calls=0,AD_calls=0,GPU_calls=0,events=[])
def checked(i):
 p=Path(i['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==i['sha256'];return p
def load(i):
 with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(c,n):report['checks']+=1;assert bool(c),n
try:
 parent=json.loads(checked(S['parent']).read_text());check(parent['status']=='measured_domain_pooling' and parent['geometry_calls']==2,'completed two geometry events');guard=json.loads(checked(S['parent_guard']).read_text());check('status' not in guard,'clean producer guard')
 source=json.loads(checked(S['source_archive']).read_text())
 for x in source['sources']:checked(x['archive']);check(x['archive']['sha256']==x['original']['sha256'],'exact tested source archive')
 a=load(parent['initial'])
 def measure(v,name,grid,remote):
  weight=v['area_'+grid.lower()][2:-2,2:-2,None].astype(LD)*v['dzt'].astype(LD)*v['hfac'+grid][2:-2,2:-2].astype(LD)
  if remote:weight=weight*np.broadcast_to(np.arange(8)[:,None,None]>=6,weight.shape)
  q=v[name][2:-2,2:-2].astype(LD);return np.sum(q*weight.reshape(weight.shape+(1,)*(q.ndim-3)),axis=(0,1,2),dtype=LD)
 for event in parent['events']:
  z=event['depth_m'];b=load(event['arrays']);check(all(np.isfinite(x).all() for x in b.values()),'finite complete target')
  roots=np.arange(80)
  def root(x):
   while roots[x]!=x:x=roots[x]
   return x
  for i,j in np.ndindex((8,10)):
   for di,dj,openface in ((1,0,b['hu'][i+2,j+2]>0),(0,1,b['hv'][i+2,j+2]>0)):
    if openface and i+di<8 and j+dj<10:roots[root(10*i+j)]=root(10*(i+di)+j+dj)
  wet=b['maskT'][2:-2,2:-2,-1];labels=np.asarray([root(i) for i in range(80)]).reshape((8,10));check(len(set(labels[wet]))==(3 if z==0 else 2),'independent union-find topology');check(labels[6,0]!=labels[0,0] and (labels[0,0]==labels[3,0])==(z>0),'untouched basin isolated')
  rows=[]
  for r in event['inventories']:
   name,grid=r['name'],r['grid'];global0=measure(a,name,grid,False);global1=measure(b,name,grid,False);before=measure(a,name,grid,True);after=measure(b,name,grid,True);check(np.all(abs(global1-global0)<=LD('1e-12')*abs(global0)+LD('1e-3')),'original global inventory criterion '+name)
   factor=LD(1) if z==0 or grid=='V' else (LD(320)/321 if grid=='T' else LD(80)/81)
   check(np.all(abs(after-before*factor)<=LD('1e-12')*abs(before)+LD('1e-3')),'independent analytical dilution '+name)
   check(np.array_equal(a['hfac'+grid][8:10,2:12],b['hfac'+grid][8:10,2:12]),'remote geometry unchanged '+grid)
   unchanged=bool(np.all(abs(after-before)<=LD('1e-12')*abs(before)+LD('1e-3')));check(unchanged==r['remote_unchanged'],'independent locality classification')
   rows.append(dict(name=name,grid=grid,relative_remote_inventory_change=[str(v) for v in (after-before)/np.where(before!=0,before,LD(1))],remote_unchanged=unchanged,expected_factor=str(factor)))
  report['events'].append(dict(depth_m=z,independent_component_count=len(set(labels[wet])),fields=rows))
 report.update(status='verified_counterexample',parent=S['parent'],source_archive=S['source_archive'],global_inventory_passed=True,untouched_component_locality_passed=False,
               finding='At75m the third basin loses1/321ofitsT-grid tracer/tendency histories and1/81ofitsU-grid kinematic momentum histories; itsV-grid histories remain unchanged. Its geometry/isolation are unchanged and global inventories pass.',
               scope='Separate physical-sufficiency discriminator for the explicitly documented domain-pooling convention. Temperature/salinity integrals and kinematic momentum/history measures only, with no dynamical, pressure, energy or water-mass event adoption. Original passage cases/criteria remain unchanged.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({n:report.get(n) for n in ('status','seconds','finding','error')}),flush=True)
if report['status']!='verified_counterexample':raise SystemExit(1)
