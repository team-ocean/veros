"""Independent per-component pooling equations and legacy-path compatibility."""
import ast,copy,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'wet-component-policy-saved-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'wet-component-policy-saved-v1.json';assert not OUT.exists();LD=np.longdouble;START=time.perf_counter();r=dict(status='running',model_calls=0,geometry_calls=0,AD_calls=0,GPU_calls=0,checks=0,events=[])
def checked(i):
 p=Path(i['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==i['sha256'];return p
def load(i):
 with np.load(checked(i),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(c,n):r['checks']+=1;assert bool(c),n
try:
 p=json.loads(checked(S['parent']).read_text());check(p['status']=='measured_component_policy' and p['geometry_calls']==4,'all4policy/depth measurements');guard=json.loads(checked(S['parent_guard']).read_text());check('status' not in guard,'clean producer guard')
 legacy=json.loads(checked(S['legacy']).read_text());a=load(p['initial']);original=load(legacy['initial']);check(a.keys()==original.keys() and all(np.array_equal(a[n],original[n]) for n in a),'exact original incoming state')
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
 for event in p['events']:
  b=load(event['arrays']);z=event['depth_m'];policy=event['policy'];check(all(np.isfinite(v).all() for v in b.values()),'finite target arrays');labels=components(b);wet=b['maskT'][2:-2,2:-2,-1];basins=np.unique(labels[wet]);check(len(basins)==(3 if z==0 else 2),'independent topology')
  remote=labels==labels[6,0];check(not remote[0,0] and np.all(remote[6:8]),'remote basin remains isolated')
  if policy=='domain':
   old=load(next(x['arrays'] for x in legacy['events'] if x['depth_m']==z));check(b.keys()==old.keys() and all(np.array_equal(b[n],old[n]) for n in b),'complete exact legacy output')
  rows=[]
  for field in event['inventories']:
   name,grid=field['name'],field['grid'];oldvol,newvol=volume(a,grid),volume(b,grid);oldvalue=a[name][2:-2,2:-2].astype(LD);actual=b[name][2:-2,2:-2].astype(LD);extra=(1,)*(actual.ndim-3);expected=np.zeros_like(actual);oldwet=np.sum(oldvol,axis=2)>0
   regions=[np.ones((8,10),bool)] if policy=='domain' else [labels==k for k in basins]
   for region in regions:
    I=np.sum(oldvalue*(oldvol*region[...,None]).reshape(oldvol.shape+extra),axis=(0,1,2),dtype=LD);Vold=np.sum(oldvol*region[...,None],dtype=LD);Vnew=np.sum(newvol*region[...,None],dtype=LD)
    ratio=Vold/Vnew;mean=I/Vnew;full=region[...,None]& (newvol>0);keep=full&oldwet[...,None]
    prediction=np.where(keep.reshape(keep.shape+extra),oldvalue*ratio,mean.reshape((1,1,1)+mean.shape))
    expected+=np.where(full.reshape(full.shape+extra),prediction,0)
    if policy=='components':
     after=np.sum(actual*(newvol*region[...,None]).reshape(newvol.shape+extra),axis=(0,1,2),dtype=LD);check(np.all(abs(after-I)<=LD('1e-12')*abs(I)+LD('1e-3')),'independent component inventory '+name)
   check(np.all(abs(actual-expected)<=LD('1e-12')*(abs(expected)+1)),'independent pooling field equation '+name)
   I0=np.sum(oldvalue*oldvol.reshape(oldvol.shape+extra),axis=(0,1,2),dtype=LD);I1=np.sum(actual*newvol.reshape(newvol.shape+extra),axis=(0,1,2),dtype=LD);check(np.all(abs(I1-I0)<=LD('1e-12')*abs(I0)+LD('1e-3')),'global inventory '+name)
   change=actual[remote]-oldvalue[remote]
   if policy=='components':check(np.array_equal(b[name][8:10,2:12],a[name][8:10,2:12]),'exact untouched component field '+name)
   rows.append(dict(name=name,maximum_field_equation_error=float(np.max(abs(actual-expected))),maximum_remote_field_change=float(np.max(abs(change)))))
  r['events'].append(dict(policy=policy,depth_m=z,component_count=len(basins),fields=rows))
 # Compare syntax trees after removing only the new explicitly selected branch.
 def archived(item):
  data=json.loads(checked(item).read_text());result={}
  for x in data['sources']:
   check(x['archive']['sha256']==x['original']['sha256'],'archived exact source');q=checked(x['archive']);result[Path(x['original']['path']).name]=ast.parse(q.read_text())
  return result
 old,new=archived(S['legacy_source']),archived(S['current_source'])
 def function(tree,name):return next(copy.deepcopy(n) for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name)
 def without_keyword(fn,name):
  i=next(i for i,v in enumerate(fn.args.kwonlyargs) if v.arg==name);fn.args.kwonlyargs.pop(i);fn.args.kw_defaults.pop(i)
 def equal(x,y,label):check(ast.dump(x)==ast.dump(y),label)
 for name in ('remap_cell_averages','remap_column_inventories','remap_connected_inventories','vertical_grid'):equal(function(old['remapping.py'],name),function(new['remapping.py'],name),'unchanged '+name)
 fn=function(new['remapping.py'],'remap_carry');without_keyword(fn,'component_labels');fn.body=[n for n in fn.body if not(isinstance(n,ast.If) and 'component_labels' in {x.id for x in ast.walk(n.test) if isinstance(x,ast.Name)}) and not(isinstance(n,ast.FunctionDef) and n.name=='redistribute_field')]
 for n in ast.walk(fn):
  if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='redistribute_field':n.func.id='remap_connected_inventories'
 equal(function(old['remapping.py'],'remap_carry'),fn,'original remap path')
 fn=function(new['wet_geometry.py'],'opening');without_keyword(fn,'redistribution');fn.body=[n for n in fn.body if not(isinstance(n,ast.If) and 'redistribution' in {x.id for x in ast.walk(n.test) if isinstance(x,ast.Name)}) and not(isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='component_labels' for t in n.targets))]
 for n in ast.walk(fn):
  if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='remap_carry':n.keywords=[k for k in n.keywords if k.arg!='component_labels']
 equal(function(old['wet_geometry.py'],'opening'),fn,'original domain opening path')
 aold=old['integration.py'];anew=new['integration.py'];fo=function(aold,'with_wet_geometry');fn=function(anew,'with_wet_geometry');without_keyword(fn,'redistribution');fn.body[0]=copy.deepcopy(fo.body[0])
 for n in ast.walk(fn):
  if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='opening':n.keywords=[k for k in n.keywords if k.arg!='redistribution']
 equal(fo,fn,'original public default method')
 for tree in (aold,anew):
  for cls in tree.body:
   if isinstance(cls,ast.ClassDef):cls.body=[n for n in cls.body if not(isinstance(n,ast.FunctionDef) and n.name=='with_wet_geometry')]
 equal(aold,anew,'all other integration code unchanged')
 r.update(status='verified_component_policy',parent=S['parent'],legacy_default_exact=True,other_remap_and_integration_paths_preserved=True,component_equations_verified=True,untouched_basin_exact=True,scope='Independent long-double field/inventory pooling equations over four retained geometry events, union-find topology, complete legacy output replay and syntax-tree isolation of the explicit new option. Fixed-concentration bathymetry and other integration/remapping paths unchanged. No pressure/dynamical, water-mass/energy, continuum-passage or full-response derivative adoption follows from this saved audit.')
except Exception as e:r.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
r['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({n:r.get(n) for n in ('status','seconds','legacy_default_exact','component_equations_verified','untouched_basin_exact','error')}),flush=True)
if r['status']!='verified_component_policy':raise SystemExit(1)
