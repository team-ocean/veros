"""Saved-state diagnostic of omitted conservative W-grid TKE advection."""
from pathlib import Path
import ast,hashlib,json,time,traceback,sys
import numpy as np
import scipy
from scipy.linalg import expm
from scipy.integrate import solve_ivp
B=Path(__file__).resolve().parent
SP=B/'background-tke-transport-screen-v1-specification.json';SPEC=json.loads(SP.read_text())
OUT=B/'background-tke-transport-screen-v1.json';assert not OUT.exists();START=time.perf_counter();L=np.longdouble
result=dict(status='running',checks=0,native_steps=0,AD_calls=0,moment_solves=0,cases=[])
def ref(p):
 p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(okay,name):
 result['checks']+=1;assert bool(okay),name

def projected(a):
 t=int(a['tau']);h=a['dzt'].astype(L);width=a['dzw'].astype(L).copy();width[-1]/=2;out=[]
 for n,mask in [('u','maskU'),('v','maskV')]:
  u=a[n][...,t].astype(L)*a[mask];v=np.zeros_like(u)
  v[...,:-1]=.5*(u[...,1:]*h[1:]+u[...,:-1]*h[:-1])/width[:-1]
  v[...,-1]=u[...,-1]*.5*h[-1]/width[-1];v[...,0]+=u[...,0]*.5*h[0]/width[0]
  if n=='u':
   m=a['maskW'][:-1,:,:-1]*a['maskW'][1:,:,:-1];v[:-1,:,1:]+=v[:-1,:,:-1]*width[:-1]/width[1:]*(1-m);v[:-1,:,:-1]*=m
  else:
   m=a['maskW'][:,:-1,:-1]*a['maskW'][:,1:,:-1];v[:,:-1,1:]+=v[:,:-1,:-1]*width[:-1]/width[1:]*(1-m);v[:,:-1,:-1]*=m
  out.append(v)
 u,v=out;w=a['w_wgrid'].astype(L).copy();w[...,0]=0
 div=(u[1:,1:]-u[:-1,1:])/(a['cost'][None,1:,None]*a['dxt'][1:,None,None])
 div+=(a['cosu'][None,1:,None]*v[1:,1:]-a['cosu'][None,:-1,None]*v[1:,:-1])/(a['cost'][None,1:,None]*a['dyt'][None,1:,None])
 w[1:,1:]=np.cumsum(-width*div,axis=-1)
 return u,v,w,width

def direct_flux(a,vel):
 u,v,w,width=vel;t=int(a['tau']);e=a['tke'][...,t].astype(L)
 fx=.5*u[1:4,2:4]*(e[2:5,2:4]+e[1:4,2:4])-.5*abs(u[1:4,2:4])*(e[2:5,2:4]-e[1:4,2:4])*a['maskW'][2:5,2:4]*a['maskW'][1:4,2:4]
 fy=.5*a['cosu'][None,1:4,None]*v[2:4,1:4]*(e[2:4,2:5]+e[2:4,1:4])-.5*abs(a['cosu'][None,1:4,None]*v[2:4,1:4])*(e[2:4,2:5]-e[2:4,1:4])*a['maskW'][2:4,2:5]*a['maskW'][2:4,1:4]
 fz=np.zeros((2,2,4),dtype=L);fz[...,:3]=.5*w[2:4,2:4,:3]*(e[2:4,2:4,1:]+e[2:4,2:4,:3])-.5*abs(w[2:4,2:4,:3])*(e[2:4,2:4,1:]-e[2:4,2:4,:3])*a['maskW'][2:4,2:4,1:]*a['maskW'][2:4,2:4,:3]
 tendency=-(fx[1:]-fx[:-1])/(a['cost'][None,2:4,None]*a['dxt'][2:4,None,None])-(fy[:,1:]-fy[:,:-1])/(a['cost'][None,2:4,None]*a['dyt'][None,2:4,None])
 tendency-=np.concatenate((fz[...,:1],np.diff(fz,axis=-1)),axis=-1)/width
 return tendency

def advection_matrices(a,vel):
 u,v,w,width=vel;vol=(a['area_t'][2:4,2:4,None].astype(L)*width).ravel();up=np.zeros((16,16),dtype=L);center=np.zeros_like(up)
 def node(i,j,k):return ((i-2)*2+j-2)*4+k
 def face(left,right,speed,area):
  f=speed*area
  if f>=0:donor,receiver,rate=left,right,f
  else:donor,receiver,rate=right,left,-f
  up[donor,donor]-=rate/vol[donor];up[receiver,donor]+=rate/vol[receiver]
  for column in (left,right):center[left,column]-=f/(2*vol[left]);center[right,column]+=f/(2*vol[right])
 for i in (2,3):
  for j in (2,3):
   for k in range(4):face(node(i,j,k),node(2+(i-1)%2,j,k),u[i,j,k],L(a['dyt'][j])*width[k])
  for k in range(4):face(node(i,2,k),node(i,3,k),v[i,2,k]*L(a['cosu'][2]),L(a['dxt'][i])*width[k])
 for i in (2,3):
  for j in (2,3):
   for k in range(3):face(node(i,j,k),node(i,j,k+1),w[i,j,k],L(a['area_t'][i,j]))
 return up,center,vol

def moments(old,production,matrix,dt):
 n=old.size;z=np.zeros((2*n+1,2*n+1));z[:n,:n]=matrix;z[:n,-1]=production;z[n:2*n,:n]=np.eye(n)
 start=np.r_[old,np.zeros(n),1.];value=expm(float(dt)*z)@start
 def rhs(t,y):return np.r_[matrix@y[:n]+production,y[:n]]
 other=solve_ivp(rhs,(0,float(dt)),start[:2*n],method='DOP853',rtol=1e-13,atol=1e-17)
 check(other.success and np.allclose(value[:2*n],other.y[:,-1],rtol=1e-11,atol=1e-16),'independent affine exponential and ODE moments')
 result['moment_solves']+=1
 return value[:n].astype(L),value[n:2*n].astype(L)/dt

def run():
 checked(SPEC['producer']);raw=json.loads(checked(SPEC['parent']).read_text());proof=json.loads(checked(SPEC['physical_verification']).read_text());primary=json.loads(checked(raw['specification']).read_text())
 check(proof['three_step_circulation_admitted'] and raw['status']=='measured','verified existing circulation states')
 for item in SPEC['sources']:checked(item)
 helper=checked(SPEC['independent_midpoint']);node=next(n for n in ast.parse(helper.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='mixing_mid');scope=dict(np=np,LD=L);exec(compile(ast.Module(body=[node],type_ignores=[]),str(helper),'exec'),scope)
 s=raw['settings'];dt=L(s['dt_mom']);rho=L(s['rho_0']);eps=L(np.finfo(float).eps);crit=primary['physical_criteria']
 useful=next(v for v in raw['FD'] if v['epsilon']==.001 and v['sign']==1)
 rows=[('baseline',raw['initial'],raw['baseline']['states'][0]),('useful',useful['initial'],useful['states'][0])]
 for label,initial,endpoint in rows:
  a,b=read(initial),read(endpoint);t0,t1=int(a['tau']),int(b['tau']);check(not s['enable_partial_cells'] and not s['coord_degree'] and np.all(a['cost']==1) and np.all(a['cosu']==1),'declared flat Cartesian metric scope')
  check(np.all(a['area_t'][2:4,2:4]==a['dxt'][2]*a['dyt'][2]),'uniform face-volume metric')
  vel=projected(a);u,v,w,width=vel
  projection_errors={n:float(np.max(abs(value-b[n]))) for n,value in zip(('u_wgrid','v_wgrid','w_wgrid'),(u,v,w))}
  check(all(np.allclose(value,b[n],rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']) for n,value in zip(('u_wgrid','v_wgrid','w_wgrid'),(u,v,w))),'independent native Wvelocity projection')
  check(np.all(v[2:4,1]==0) and np.all(v[2:4,3]==0),'closed meridional advection faces')
  up,center,volume=advection_matrices(a,vel);diff=up-center;old=a['tke'][2:4,2:4,:,t0].astype(L).ravel();source=b['K_diss_v'][2:4,2:4].astype(L).ravel();actual=direct_flux(a,vel).ravel();scale=np.max(abs(up)@abs(old))
  check(np.max(abs(up@old-actual))<=500*eps*scale,'independent donor-face generator matches native upwind flux divergence')
  off=up-np.diag(np.diag(up));check(np.all(off>=0) and np.all(np.diag(up)<=0),'upwind generator is Metzler with nonpositive diagonal')
  mass=np.max(abs(volume@up));check(mass<=500*eps*np.max(volume@abs(up)),'weighted conservative advection generator')
  check(np.max(abs(up@np.ones(16,dtype=L)))<=500*eps*np.max(np.sum(abs(up),axis=1)),'constant-field initial negative control')
  midpoint=scope['mixing_mid'](b,s);rate=L(s['c_k'])*np.sqrt(2/midpoint);gamma=L(s['c_eps'])*np.sqrt(midpoint/2);loss=(gamma+np.concatenate((rate[...,:3]*midpoint[...,:3],np.zeros((2,2,1),dtype=L)),axis=-1)).ravel();k=b['kappaM'][2:4,2:4].astype(L)
  q=np.zeros((16,16),dtype=L)
  for i in range(2):
   for j in range(2):
    base=(i*2+j)*4
    for level in range(3):
     f=L(s['alpha_tke'])*.5*(k[i,j,level]+k[i,j,level+1])/L(a['dzt'][level+1]);left,right=base+level,base+level+1
     q[left,right]+=f/width[level];q[left,left]-=f/width[level];q[right,left]+=f/width[level+1];q[right,right]-=f/width[level+1]
  variants=[]
  for name,transport in [('omitted',np.zeros_like(up)),('centered_diagnostic',center),('native_upwind',up)]:
   matrix=q+transport-np.diag(loss);end,mean=moments(np.asarray(old,float),np.asarray(source,float),np.asarray(matrix,float),dt)
   balance=old+dt*source+dt*(q+transport)@mean-end-dt*loss*mean;denominator=np.max(old+dt*source+dt*np.maximum((q+transport)@mean,0))
   check(np.max(abs(balance))<=500*eps*denominator,'conditional exact source/transport/work/heat bank identity')
   if name!='centered_diagnostic':check(np.all(end>=0) and np.all(mean>=0),'positive conditional physical energy and mean')
   target=(rate.ravel()*mean).reshape(2,2,4);root=float(np.max(abs(k-target)/np.maximum(k,target)))
   work=rho*dt*np.sum((rate*midpoint).ravel()*mean*volume*np.tile([1,1,1,0],4));heat=rho*dt*np.sum(gamma.ravel()*mean*volume)
   if name=='omitted':
    check(np.allclose(end.reshape(2,2,4),b['tke'][2:4,2:4,:,t1],rtol=1e-11,atol=1e-16) and np.allclose(mean.reshape(2,2,4),b['tke_diss'][2:4,2:4]/gamma,rtol=1e-11,atol=1e-16),'no-advection reference reproduces saved native endpoint and mean')
    check(root<=crit['root_absolute'],'original no-advection constitutive root')
   variants.append(dict(name=name,maximum_constitutive_root_residual=root,conditional_mixing_work_J=float(work),conditional_heat_J=float(heat),maximum_energy_change=float(np.max(abs(end-b['tke'][2:4,2:4,:,t1].ravel()))),minimum_energy=float(end.min())))
  def movement(matrix):return float(.5*rho*dt*np.sum(abs(matrix@old)*volume))
  cfl=float(dt*np.max(-np.diag(up)));native_ab=old+(L('1.5')+L(s['AB_eps']))*dt*(up@old)
  result['cases'].append(dict(label=label,initial=initial,endpoint=endpoint,Wprojection_errors=projection_errors,weighted_generator_conservation_error=float(mass),maximum_outgoing_CFL=cfl,minimum_zero_history_native_AB_energy=float(native_ab.min()),upwind_redistributed_energy_J=movement(up),centered_redistributed_energy_J=movement(center),upwind_diffusion_redistributed_energy_J=movement(diff),native_upwind_divergence_error=float(np.max(abs(up@old-actual))),variants=variants))
 base,use=result['cases'];lookup=lambda row,name:next(v for v in row['variants'] if v['name']==name)
 responses={name:lookup(use,name)['conditional_mixing_work_J']-lookup(base,name)['conditional_mixing_work_J'] for name in ('omitted','centered_diagnostic','native_upwind')}
 check(result['moment_solves']==6,'frozen six conditional moment calculations')
 active=max(lookup(c,'native_upwind')['maximum_constitutive_root_residual'] for c in result['cases'])>crit['root_absolute']
 result.update(status='verified',transport_is_resolved=bool(max(c['upwind_redistributed_energy_J'] for c in result['cases'])>0),conditional_transport_disturbs_original_root=bool(active),conditional_first_interval_circulation_responses_J=responses,conditional_upwind_response_shift_J=responses['native_upwind']-responses['omitted'],decision='Omitted native upwind transport is active and requires a recoupled constitutive solve before physical extension.' if active else 'Current fixture does not resolve a constitutive effect from omitted transport; select a discriminating fixture before new physics.',scope='Two saved first-interval points at original+.001circulation change. Native upwind spatial operator and centered/diffusive decomposition, frozen actual coefficients/rates/source. Exact conditional moments are not a recoupled ocean trajectory or adoption test. Centered result is a diagnostic only; no integration scheme or acceptance threshold changes.',versions=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__))
try:
 run()
except Exception:
 result.update(status='failed',error=traceback.format_exc())
finally:
 result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START);OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','moment_solves','transport_is_resolved','conditional_transport_disturbs_original_root','conditional_first_interval_circulation_responses_J','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
