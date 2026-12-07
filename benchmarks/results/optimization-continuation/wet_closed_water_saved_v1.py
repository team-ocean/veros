"""Independent saved-array water, pressure, and nominal-inventory equations."""
import ast, copy, hashlib, json, time, traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'wet-closed-water-saved-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'wet-closed-water-saved-v1.json';assert not OUT.exists();LD=np.longdouble;START=time.perf_counter();r=dict(status='running',checks=0,model_calls=0,geometry_calls=0,AD_calls=0,GPU_calls=0,events=[])
def checked(i):
 p=Path(i['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==i['sha256'];return p
def load(i):
 with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(c,n):r['checks']+=1;assert bool(c),n
def components(b):
 root=list(range(80))
 def find(i):
  while i!=root[i]:i=root[i]
  return i
 for i,j in np.ndindex((8,10)):
  for di,dj,face in ((1,0,b['hu'][i+2,j+2]),(0,1,b['hv'][i+2,j+2])):
   if i+di<8 and j+dj<10 and face>0:root[find(i*10+j)]=find((i+di)*10+j+dj)
 return np.asarray([find(i) for i in range(80)]).reshape(8,10)
def volume(v,grid):return v['area_'+grid.lower()][2:-2,2:-2,None].astype(LD)*v['dzt'].astype(LD)*v['hfac'+grid][2:-2,2:-2].astype(LD)
def surface(v):return v['area_t'][2:-2,2:-2].astype(LD)*v['maskT'][2:-2,2:-2,-1]
try:
 p=json.loads(checked(S['parent']).read_text());check(p['status']=='measured_native_closed_water' and p['geometry_calls']==10,'ten completed events');g=LD(str(p['gravity']));legacy=json.loads(checked(S['legacy']).read_text());oldinitial=load(legacy['initial']);a0=load(p['initials']['zero']);check(a0.keys()==oldinitial.keys() and all(np.array_equal(a0[n],oldinitial[n]) for n in a0),'exact archived original input')
 for event in p['events']:
  b=load(event['arrays']);a=load(p['initials'][event['seed']]);mode=event['mode'];depth=event['depth_m'];labels=components(b);wet=b['maskT'][2:-2,2:-2,-1];basins=np.unique(labels[wet]);check(len(basins)==(3 if depth==0 else 2),'independent target topology');check(all(np.isfinite(v).all() for v in b.values()),'finite target')
  if event['seed']=='zero' and mode!='closed':
   old=load(next(e['arrays'] for e in legacy['events'] if e['policy']==mode and e['depth_m']==depth));check(b.keys()==old.keys() and all(np.array_equal(b[n],old[n]) for n in b),'complete exact legacy output')
  if mode!='closed':continue
  other=load(next(e['arrays'] for e in p['events'] if e['seed']==event['seed'] and e['mode']=='components' and e['depth_m']==depth))
  check(b.keys()==other.keys() and all(np.array_equal(b[n],other[n]) for n in b if n not in ('psi','ssh')),'all nominal fields exact versus original component map')
  area0,area1=surface(a),surface(b);v0,v1=volume(a,'T').sum(2),volume(b,'T').sum(2);eta0=a['psi'][2:-2,2:-2].astype(LD)/g;eta1=b['psi'][2:-2,2:-2].astype(LD)/g;rows=[]
  for label in basins:
   region=labels==label;oldarea=np.sum(area0[region],dtype=LD);newarea=np.sum(area1[region],dtype=LD);mean=np.sum(area0[region,None]*eta0[region],axis=0,dtype=LD)/oldarea
   base=np.where((area0[region]>0)[:,None],eta0[region],mean)
   offset=(np.sum(v0[region]-v1[region],dtype=LD)+np.sum(area0[region,None]*eta0[region]-area1[region,None]*base,axis=0,dtype=LD))/newarea
   expected=base+offset
   check(np.all(abs(eta1[region]-expected)<=LD('1e-12')*(1+abs(expected))),'independent area-mean pressure equation')
   old=np.sum(v0[region],dtype=LD)+np.sum(area0[region,None]*eta0[region],axis=0,dtype=LD);new=np.sum(v1[region],dtype=LD)+np.sum(area1[region,None]*eta1[region],axis=0,dtype=LD)
   magnitude=np.sum(abs(v0[region])+abs(v1[region]),dtype=LD)+np.sum(abs(area0[region,None]*eta0[region])+abs(area1[region,None]*eta1[region]),axis=0,dtype=LD)
   bound=500*np.finfo(np.float64).eps*magnitude
   check(np.all(abs(new-old)<=bound),'independent native water storage each history')
   for name,grid in p['fields']:
    oldvol,newvol=volume(a,grid)*region[...,None],volume(b,grid)*region[...,None];value0=a[name][2:-2,2:-2].astype(LD);value1=b[name][2:-2,2:-2].astype(LD);extra=(1,)*(value0.ndim-3);I0=np.sum(value0*oldvol.reshape(oldvol.shape+extra),axis=(0,1,2),dtype=LD);I1=np.sum(value1*newvol.reshape(newvol.shape+extra),axis=(0,1,2),dtype=LD)
    check(np.all(abs(I1-I0)<=LD('1e-12')*abs(I0)+LD('1e-3')),'independent original nominal inventory '+name)
   rows.append(dict(component=int(label),history_water_residual_m3=[float(x) for x in new-old],roundoff_bound_m3=[float(x) for x in bound],height_offsets_m=[float(x) for x in offset]))
  top=b['dzt'][-1]*b['hfacT'][2:-2,2:-2,-1]
  check(np.all((top[...,None]+eta1)[wet]>0),'positive actual top-cell water all histories')
  check(np.allclose(b['ssh'],b['psi'][...,int(b['tau'])]/float(g),rtol=0,atol=1e-14),'current SSH agrees with authoritative pressure')
  check(all(np.array_equal(b[n][8:10,2:12],a[n][8:10,2:12]) for n in ['psi','ssh']+[x[0] for x in p['fields']]),'exact untouched basin pressure, SSH and prognostic histories')
  r['events'].append(dict(seed=event['seed'],depth_m=depth,component_count=len(basins),budgets=rows))
 # Isolate the only new executed branch. The old three-inventory validation is normalized explicitly.
 old=ast.parse(checked(S['before_wet_geometry']).read_text());new=ast.parse(checked(S['current_wet_geometry']).read_text())
 def fn(tree,name):return next(copy.deepcopy(x) for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
 a,b=fn(old,'opening'),fn(new,'opening');validation=next(x for x in a.body if isinstance(x,ast.If) and isinstance(x.test,ast.Compare) and 'conserve' in ast.unparse(x.test));clean=[]
 for n in b.body:
  if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('inventories','conserve_water','required') for t in n.targets):continue
  if isinstance(n,ast.If) and 'conserve_water' in {x.id for x in ast.walk(n.test) if isinstance(x,ast.Name)}:continue
  if isinstance(n,ast.If) and 'inventories' in {x.id for x in ast.walk(n.test) if isinstance(x,ast.Name)}:n=copy.deepcopy(validation)
  clean.append(n)
 b.body=clean;check(ast.dump(a)==ast.dump(b),'unchanged original opening path apart from explicit validation and closed-water branch')
 check(len(r['events'])==4,'all four closed-water events independently verified')
 r.update(status='verified_native_closed_water',legacy_defaults_exact=True,nominal_fields_unchanged=True,all_history_component_water_closed=True,untouched_basin_exact=True,source_branch_isolated=True,parent=S['parent'],scope='Native reference-depth plus linear-free-surface water budgets only. Reference-volume tracer/momentum convention retained. Energy/work and variable-volume physical excavation remain unverified.')
except Exception as e:r.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
r['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:r.get(k) for k in ('status','checks','seconds','error')}),flush=True)
if r['status']!='verified_native_closed_water':raise SystemExit(1)
