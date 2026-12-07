"""Measure component inventories during the existing domain-pooling event."""
import hashlib,json,sys,time,traceback
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;R=B.parents[2];SP=B/'wet-component-policy-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'wet-component-policy-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',model_calls=0,geometry_calls=0,AD_calls=0,GPU_calls=0,checks=0,events=[])
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(i):assert ref(i['path'])==i;return Path(i['path'])
def check(c,n):report['checks']+=1;assert bool(c),n
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def arrays(name,values):
 p=OUT/(name+'.npz');assert not p.exists();np.savez_compressed(p,**{n:np.asarray(v) for n,v in values.items()});check(p.stat().st_size<=S['budget']['maximum_archive_bytes'],'archive cap');return ref(p)
def labels(a):
 from collections import deque
 wet=a['maskT'][2:-2,2:-2,-1];out=np.full(wet.shape,-1,dtype=int);count=0
 for i,j in np.ndindex(wet.shape):
  if not wet[i,j] or out[i,j]>=0:continue
  q=deque([(i,j)]);out[i,j]=count
  while q:
   x,y=q.popleft()
   for di,dj,face in ((1,0,a['hu'][x+2,y+2]),(-1,0,a['hu'][x+1,y+2]),(0,1,a['hv'][x+2,y+2]),(0,-1,a['hv'][x+2,y+1])):
    u,v=x+di,y+dj
    if 0<=u<wet.shape[0] and 0<=v<wet.shape[1] and wet[u,v] and face>0 and out[u,v]<0:out[u,v]=count;q.append((u,v))
  count+=1
 return out,count
def inventory(a,name,grid,remote=False,merged=False):
 volume=a['area_'+grid.lower()][2:-2,2:-2,None]*a['dzt']*a['hfac'+grid][2:-2,2:-2]
 if remote:volume=volume*np.broadcast_to(np.arange(8)[:,None,None]>=6,volume.shape)
 if merged:volume=volume*np.broadcast_to(np.arange(8)[:,None,None]<6,volume.shape)
 value=a[name][2:-2,2:-2];extra=(1,)*(value.ndim-3);return np.sum(value*volume.reshape(volume.shape+extra),axis=(0,1,2))
try:
 for item in S['sources']:checked(item)
 from benchmarks.ad_demos.baseline import configure
 configure('cpu')
 import jax
 import jax.numpy as jnp
 from veros import veros_routine
 from veros.core.numerics import calc_initial_conditions_kernel
 from veros.core.geometry import connected_components
 from veros.routines import tracing_context
 sys.path.insert(0,str(R/'test'))
 from bathymetry_helpers import make_simulation
 indices=np.ones((8,10),dtype=int);indices[2]=indices[5]=0
 sim=make_simulation(bottom_indices=indices,wind=0)
 @veros_routine(supports_compilation=True)
 def rebuild(state):pass
 sim.rebuild_wet_forcing=rebuild
 fields=[]
 with sim.state.variables.unlock():
  vs=sim.state.variables
  for name,grid in [('temp','T'),('salt','T'),('u','U'),('v','V'),('du','U'),('dv','V'),('dtemp','T'),('dsalt','T'),('dHd','T')]:
   if name not in vs.fields():continue
   value=np.asarray(getattr(vs,name));h=np.arange(value.shape[-1])[None,None,None,:];k=np.arange(value.shape[2])[None,None,:,None];x=np.arange(value.shape[0])[:,None,None,None]-2;component=np.where(x<2,1,np.where(x<5,2,3))
   if name=='temp':seed=6+3*component+.2*k+.03*h
   elif name=='salt':seed=33+component+.02*h+0*k
   else:seed=1e-4*component*(h+1)*np.where(h%2==0,1,-1)+0*k
   setattr(vs,name,jnp.asarray(np.broadcast_to(seed,value.shape))*getattr(vs,'mask'+grid)[...,None]);fields.append((name,grid))
  vs.update(calc_initial_conditions_kernel(sim.state))
 prepared=sim.prepare_integrator(record_diagnostics=());initial=prepared.pack(sim.state)
 before={n:np.asarray(v) for n,v in initial.variables.items()};old_labels,count=labels(before);check(count==3,'three separate original basins')
 channel=jnp.zeros((8,10),dtype=bool).at[2,5].set(True)
 report.update(producer=ref(__file__),specification=ref(SP),fields=[list(x) for x in fields],initial=arrays('initial',before),old_component_labels=old_labels.tolist(),old_component_count=count)
 report['runtime']=dict(jax=jax.__version__,numpy=np.__version__,devices=[str(d) for d in jax.devices()],float_type=str(initial.variables.temp.dtype))
 for policy in S['redistribution_policies']:
  compiled=jax.jit(lambda depth:prepared.with_wet_geometry(initial,opening_m=depth,channel=channel,redistribution=policy))
  for depth in S['opening_depths_m']:
   report['geometry_calls']+=1;result=compiled(jnp.asarray(depth,dtype=initial.variables.dzt.dtype));jax.block_until_ready(result);prepared.check_status(result)
   after={n:np.asarray(v) for n,v in result.variables.items()};new_labels,count=labels(after)
   with tracing_context():native_labels=np.asarray(connected_components(prepared._make_state(result.variables)))
   check(all((new_labels[i,j]==new_labels[u,v])==(native_labels[i,j]==native_labels[u,v]) for i,j in np.ndindex((8,10)) for u,v in np.ndindex((8,10)) if new_labels[i,j]>=0 and new_labels[u,v]>=0),'independent/native component partition')
   check(count==(3 if depth==0 else 2),'selected local opening connectivity')
   remote=np.zeros((12,14),bool);remote[8:10,2:12]=True
   for name in ('hfacT','hfacU','hfacV','ht','hu','hv'):check(np.array_equal(after[name][remote],before[name][remote]),'unchanged remote geometry '+name)
   if policy=="domain":
    legacy=json.loads(checked(S['legacy']).read_text());old_event=next(x for x in legacy['events'] if x['depth_m']==depth)
    with np.load(checked(old_event['arrays']),allow_pickle=False) as saved:
     check(set(saved.files)==set(after) and all(np.array_equal(after[n],saved[n]) for n in after),'exact original domain output')
   rows=[]
   for name,grid in fields:
    old,new=inventory(before,name,grid),inventory(after,name,grid);ro,rn=inventory(before,name,grid,True),inventory(after,name,grid,True)
    check(np.allclose(new,old,rtol=1e-12,atol=1e-3),'original global inventory '+name)
    old_vol=after['area_'+grid.lower()][2:-2,2:-2,None]*before['hfac'+grid][2:-2,2:-2]*before['dzt'];new_vol=after['area_'+grid.lower()][2:-2,2:-2,None]*after['hfac'+grid][2:-2,2:-2]*after['dzt'];old_wet=np.sum(old_vol,axis=2)>0
    retained=np.sum(np.where(old_wet[...,None],new_vol,0));total=np.sum(new_vol);factor=retained/total if policy=="domain" else 1.
    check(np.allclose(rn,ro*factor,rtol=1e-12,atol=1e-3),'independent domain-pooling remote factor '+name)
    if depth==0 or policy=='components':check(np.allclose(rn,ro,rtol=1e-12,atol=1e-3),'closed-event remote control '+name)
    merged0,merged1=inventory(before,name,grid,merged=True),inventory(after,name,grid,merged=True)
    if policy=='components':check(np.allclose(merged1,merged0,rtol=1e-12,atol=1e-3),'component merged inventory '+name)
    rows.append(dict(merged_before=merged0.tolist(),merged_after=merged1.tolist(),name=name,grid=grid,global_before=old.tolist(),global_after=new.tolist(),remote_before=ro.tolist(),remote_after=rn.tolist(),expected_remote_factor=float(factor),remote_unchanged=bool(np.allclose(rn,ro,rtol=1e-12,atol=1e-3))))
   report['events'].append(dict(policy=policy,depth_m=depth,component_count=count,component_labels=new_labels.tolist(),arrays=arrays(policy+'-opening-'+str(depth),after),inventories=rows));save()
 report.update(status='measured_component_policy',remote_locality_passed=all(x['remote_unchanged'] for e in report['events'] if e['policy']=='components' for x in e['inventories']),scope='Explicit component policy and preserved domain default on the same three-basin event. All domain outputs reproduce the archived original numerically exactly. New policy conserves merged and untouched component histories with unchanged remote geometry. No timesteps or physical excavation/adoption claim; independent saved verification required.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
finally:save()
print(json.dumps({n:report.get(n) for n in ('status','seconds','geometry_calls','remote_locality_passed','error')}),flush=True)
if report['status']!='measured_component_policy':raise SystemExit(1)
