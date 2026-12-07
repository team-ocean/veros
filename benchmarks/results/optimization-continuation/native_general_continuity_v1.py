"""Original-equation manufactured and derivative checks for generalized continuity."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
from decimal import Decimal as D,localcontext
import hashlib,json,time,traceback
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax,jax.numpy as jnp
import numpy as np
from compensated_face_prefix_v3 import continuity
B=Path(__file__).resolve().parent;SP=B/'native-general-continuity-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-general-continuity-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],cases=[],native_model_steps=0,ODE_integrations=0,AD_calls=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def dec(v):return D.from_float(float(v))
def exact(args,partial):
 u,v,dz,dx,dy,cost,cosu,mask,fu,fv=args;out=np.zeros_like(u)
 with localcontext() as ctx:
  ctx.prec=80
  for i in range(2,u.shape[0]-2):
   for j in range(2,u.shape[1]-2):
    total=D(0)
    for k in range(u.shape[2]):
     ue,uw,vn,vs=(dec(u[i,j,k]),dec(u[i-1,j,k]),dec(v[i,j,k]),dec(v[i,j-1,k]))
     if partial:ue*=dec(fu[i,j,k]);uw*=dec(fu[i-1,j,k]);vn*=dec(fv[i,j,k]);vs*=dec(fv[i,j-1,k])
     increment=-dec(dz[k])*((ue-uw)/(dec(cost[j])*dec(dx[i]))+(dec(cosu[j])*vn-dec(cosu[j-1])*vs)/(dec(cost[j])*dec(dy[j])))
     total+=increment if partial else increment*dec(mask[i,j,k]);out[i,j,k]=float(total*(dec(mask[i,j,k]) if partial else D(1)))
 return out
def manufactured(cyclic,kind,spherical):
 nx,ny,nz=4,3,4;shape=(nx+4,ny+4,nz);rng=np.random.default_rng(481);bottom=np.ones((nx,ny),int) if kind=='full' else np.array([[1,2,0],[3,1,2],[1,4,1],[2,2,1]]);fraction=np.zeros(shape)
 for i in range(nx):
  for j in range(ny):
   if bottom[i,j]>0:
    fraction[i+2,j+2,bottom[i,j]-1:]=1
    if kind=='partial':fraction[i+2,j+2,bottom[i,j]-1]=.31+.1*((i+j)%4)
 def cyclicize(a):
  if cyclic:a[:2]=a[-4:-2];a[-2:]=a[2:4]
  return a
 fraction=cyclicize(fraction);mask=(fraction>0).astype(float);fu=np.zeros(shape);fv=np.zeros(shape);fu[:-1]=np.minimum(fraction[:-1],fraction[1:]);fv[:,:-1]=np.minimum(fraction[:,:-1],fraction[:,1:]);profile=np.array([-3.4,-2.2,.0004,2.2330666666666668]);u=(1+.2*np.cos(np.arange(shape[0])[:,None,None]))*profile+1e-8*rng.normal(size=shape);v=(.3+.1*np.sin(np.arange(shape[1])[None,:,None]))*profile+1e-8*rng.normal(size=shape);u=cyclicize(u)*(fu>0);v=cyclicize(v)*(fv>0);du=cyclicize(rng.normal(size=shape))*(fu>0);dv=cyclicize(rng.normal(size=shape))*(fv>0)
 dz=np.array([40.,60.,80.,120.]);dx=np.array([2900.,5300.,3125.,3847.,2900.,5300.,3125.,3847.]);dy=np.array([90000.,100000.,100000.,110000.,90000.,90000.,90000.]);lat=np.deg2rad(np.arange(shape[1])*11-33);cost=np.cos(lat) if spherical else np.ones(shape[1]);cosu=np.cos(lat+.5*np.deg2rad(11)) if spherical else np.ones(shape[1]);return (u,v,dz,dx,dy,cost,cosu,mask,fu,fv),(du,dv)
def physical(args,value,target):
 r=(slice(2,-2),slice(2,-2));area=args[3][2:-2,None].astype(L)*args[4][None,2:-2].astype(L)*args[5][None,2:-2].astype(L);w=value[r];expected=target[r];eps=L(np.finfo(float).eps);error=np.max(abs(w.astype(L)-expected.astype(L)));local_bound=500*eps*max(L('1e-30'),np.max(abs(expected.astype(L))));rate=np.sum(w[...,-1].astype(L)*area);volume_bound=500*eps*np.sum(abs(w[...,-1].astype(L)*area));return dict(local_error_m_s=float(error),local_bound_m_s=float(local_bound),surface_volume_m3_s=float(rate),volume_bound_m3_s=float(volume_bound),passed=bool(error<=local_bound and abs(rate)<=volume_bound))
try:
 checked(SPEC['producer']);checked(SPEC['helper']);functions={}
 for partial in (False,True):
  def make(partial):
   def function(u,v,dz,dx,dy,cost,cosu,mask,fu,fv):return continuity(jnp,u,v,dz,dx,dy,cost,cosu,mask,barrier=jax.lax.optimization_barrier,hfacU=fu if partial else None,hfacV=fv if partial else None)
   forward=jax.jit(function)
   def tangent(u,v,du,dv,*rest):return jax.jvp(lambda x,y:forward(x,y,*rest),(u,v),(du,dv))[1]
   def reverse(u,v,seed,*rest):return jax.vjp(lambda x,y:forward(x,y,*rest),u,v)[1](seed)
   return forward,jax.jit(tangent),jax.jit(reverse)
  functions[partial]=make(partial)
 for cyclic,kind,spherical in SPEC['manufactured_cases']:
  partial=kind=='partial';args,direction=manufactured(cyclic,kind,spherical);numpy=continuity(np,*args[:8],hfacU=args[8] if partial else None,hfacV=args[9] if partial else None);fun,jvp,vjp=functions[partial];ja=tuple(map(jnp.asarray,args));device=np.asarray(fun(*ja));target=exact(args,partial);label=f'{cyclic}-{kind}-{spherical}';p=OUT/(label+'.npz');np.savez_compressed(p,numpy=numpy,jax=device,reference=target);entry=dict(label=label,arrays=ref(p),backends={});report['cases'].append(entry);save();check(np.array_equal(numpy,device),'NumPy/JAX64bitwise parity')
  for name,value in [('numpy',numpy),('jax',device)]:entry['backends'][name]=physical(args,value,target);save();check(entry['backends'][name]['passed'],'original masked/fractional mathematical and closed-volume precision')
  tangent=np.asarray(jvp(ja[0],ja[1],*map(jnp.asarray,direction),*ja[2:]));report['AD_calls']+=1;expected=exact((direction[0],direction[1],*args[2:]),partial);r=(slice(2,-2),slice(2,-2));entry['maximum_directional_error']=float(np.max(abs(tangent[r]-expected[r])));check(np.allclose(tangent[r],expected[r],rtol=1e-10,atol=1e-12),'independent original-equation velocity directional derivative');seed=np.zeros_like(device);seed[r]=np.cos(np.arange(target[r].size)).reshape(target[r].shape);gu,gv=map(np.asarray,vjp(ja[0],ja[1],jnp.asarray(seed),*ja[2:]));report['AD_calls']+=1;left=np.sum(gu.astype(L)*direction[0].astype(L))+np.sum(gv.astype(L)*direction[1].astype(L));right=np.sum(seed.astype(L)*tangent.astype(L));entry['transpose_absolute_error']=float(abs(left-right));check(np.isfinite(gu).all() and np.isfinite(gv).all() and np.isclose(left,right,rtol=1e-10,atol=1e-12),'finite full velocity reverse and linear transpose');save()
 old=load(SPEC['saved_validation'])
 for row in old['cases']:
  raw=load(row['native']);b=read(raw['endpoint']);t=int(b['tau']);args=(b['u'][...,t],b['v'][...,t],*[b[n] for n in ('dzt','dxt','dyt','cost','cosu','maskW')],np.ones_like(b['maskW']),np.ones_like(b['maskW']));value=np.asarray(functions[False][0](*map(jnp.asarray,args)));previous=read(row['arrays']);check(np.array_equal(value,previous['jax']),'fully wet scientific outputs bitwise preserved');report['cases'].append(dict(label=row['label'],fully_wet_bitwise_preserved=True));save()
 check(len(report['cases'])==12 and report['AD_calls']==16,'eight manufactured plus four saved cases with bounded derivatives');report.update(status='verified',general_masked_fractional_continuity_and_velocity_AD_verified=True,scope='Eight manufactured full/stepped/fractional domains with closed/periodicx and Cartesian/spherical metrics,plus four accepted saved fully wet states. Original full/partial-cell continuity equations reconstructed independently at80digits. NumPy/JAX64agree,original local/global-volume bounds and velocity JVP/VJPchecks pass; fully wet research outputs unchanged. No geometry derivative,production kernel integration or full-model/ODEclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','general_masked_fractional_continuity_and_velocity_AD_verified','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
