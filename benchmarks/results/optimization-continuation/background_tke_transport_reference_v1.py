"""Recoupled first-interval reference with conservative native upwind TKE transport."""
from pathlib import Path
import ast,hashlib,json,time,traceback
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from scipy.optimize import root
B=Path(__file__).resolve().parent
SP=B/'background-tke-transport-reference-v1-specification.json';SPEC=json.loads(SP.read_text())
OUT=B/'background-tke-transport-reference-v1.json';assert not OUT.exists();START=time.perf_counter();L=np.longdouble
result=dict(status='running',checks=0,native_steps=0,native_AD_calls=0,residual_evaluations=0,solutions=[])
def ref(p):
 p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(okay,name):
 result['checks']+=1;assert bool(okay),name

def cn(old,k,h,d,dt,forcing=None):
 dtype=np.result_type(old,k,float);matrix=np.broadcast_to(np.eye(4),old.shape+(4,)).astype(dtype).copy()
 for i in range(3):
  c=.5*dt*k[...,i]/d[i];matrix[...,i,i]+=c/h[i];matrix[...,i,i+1]-=c/h[i];matrix[...,i+1,i+1]+=c/h[i+1];matrix[...,i+1,i]-=c/h[i+1]
 rhs=2*old-np.einsum('...ij,...j->...i',matrix,old)
 if forcing is not None:rhs[...,-1]+=dt*forcing/h[-1]
 return np.linalg.solve(matrix,rhs[...,None])[...,0]

def evaluate(a,b,settings,k,adv):
 dt=settings['dt_mom'];rho=settings['rho_0'];g=settings['grav'];t0=int(a['tau']);r=(slice(2,4),slice(2,4));h=a['dzt'];d=a['dzw'];width=d.copy();width[-1]/=2
 pre={n:a[n][r][:,:,:,t0]+dt*((1.5+settings['AB_eps'])*b['d'+n][r][:,:,:,t0]-(.5+settings['AB_eps'])*a['d'+n][r][:,:,:,int(a['taum1'])]) for n in ('temp','salt')}
 extra=np.r_[np.ones(3)*2e-5,0.];temp=cn(pre['temp'],k+extra,h,d,dt,a['forc_temp_surface'][r]);reference=pre['salt'][...,:1];salt=cn(pre['salt']-reference,k+extra,h,d,dt,a['forc_salt_surface'][r])+reference
 def stratification(t,s):
  n=g*(1.67e-4*np.diff(t,axis=-1)-.78e-3*np.diff(s,axis=-1))/d[:-1];return np.concatenate((n,n[...,-1:]),axis=-1)
 nmid=.5*(stratification(pre['temp'],pre['salt'])+stratification(temp,salt));rate=settings['c_k']*np.sqrt(2/nmid);gamma=settings['c_eps']*np.sqrt(nmid/2)
 ku=.5*(k+np.roll(k,-1,axis=0));uold=a['u'][r][:,:,:,t0];u=cn(uold,ku,h,d,dt);gradient=np.diff(.5*(uold+u),axis=-1)/d[:-1];diss=np.concatenate((ku[...,:3]*gradient**2,np.zeros((2,2,1),dtype=k.dtype)),axis=-1);production=.5*(diss+np.roll(diss,1,axis=0))
 q=np.zeros((16,16),dtype=k.dtype)
 for i in range(2):
  for j in range(2):
   base=(i*2+j)*4
   for level in range(3):
    c=settings['alpha_tke']*.5*(k[i,j,level]+k[i,j,level+1])/h[level+1];left,right=base+level,base+level+1;q[left,left]-=c/width[level];q[left,right]+=c/width[level];q[right,right]-=c/width[level+1];q[right,left]+=c/width[level+1]
 loss=(gamma+np.concatenate((rate[...,:3]*nmid[...,:3],np.zeros((2,2,1),dtype=k.dtype)),axis=-1)).ravel();transport=q+adv;matrix=transport-np.diag(loss)
 z=np.zeros((33,33),dtype=k.dtype);z[:16,:16]=matrix;z[:16,32]=production.ravel();z[16:32,:16]=np.eye(16)
 old=a['tke'][r][:,:,:,t0].ravel();value=expm(dt*z)@np.r_[old,np.zeros(16),1.];end=value[:16].reshape(2,2,4);mean=value[16:32].reshape(2,2,4)/dt
 return dict(temp=temp,salt=salt,pre=pre,nmid=nmid,rate=rate,gamma=gamma,u=u,production=production,transport=transport,matrix=matrix,loss=loss,end=end,mean=mean,target=rate*mean,extra=extra,old=old)

def run():
 checked(SPEC['producer']);screen=json.loads(checked(SPEC['screen']).read_text());check(screen['status']=='verified' and screen['conditional_transport_disturbs_original_root'],'transport discriminator verified')
 raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());settings=raw['settings'];crit=primary['physical_criteria'];dt=settings['dt_mom'];rho=L(settings['rho_0']);g=L(settings['grav']);eps=L(np.finfo(float).eps)
 source=checked(SPEC['transport_helper']);nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'projected','advection_matrices'}];scope=dict(np=np,L=L);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),scope)
 for entry in screen['cases']:
  a,b=read(entry['initial']),read(entry['endpoint']);r=(slice(2,4),slice(2,4));t0,t1=int(a['tau']),int(b['tau']);check(np.all(a['v']==0),'declared zonal circulation reference');vel=scope['projected'](a);adv,center,volume=scope['advection_matrices'](a,vel);volume=volume.astype(L);kref=b['kappaM'][r]
  for mode,operator in [('omitted',np.zeros((16,16))),('native_upwind',np.asarray(adv,float))]:
   def function(z):
    result['residual_evaluations']+=1;assert result['residual_evaluations']<=SPEC['budget']['maximum_residual_evaluations'],'reference evaluation cap'
    k=kref*z.reshape(2,2,4);data=evaluate(a,b,settings,k,operator);return ((k-data['target'])/kref).ravel()
   def jacobian(z):
    values=[]
    for axis in range(16):
     point=z.astype(complex);point[axis]+=1j*1e-20;values.append(function(point).imag/1e-20)
    return np.stack(values,axis=1)
   solved=root(function,np.ones(16),jac=jacobian,method='hybr',options=dict(xtol=1e-11,maxfev=64));k=kref*solved.x.reshape(2,2,4);v=evaluate(a,b,settings,k,operator)
   actual_root=float(np.max(abs(k-v['target'])/np.maximum(k,v['target'])));check(actual_root<=crit['root_absolute'],'original all-four constitutive root')
   check(np.all(k>=0) and np.max(k)<settings['kappaM_max'] and np.all(v['nmid']>0) and np.all(v['end']>=0) and np.all(v['mean']>=0),'positive stable reference and inactive viscosity bound')
   def rhs(t,y):return np.r_[v['matrix']@y[:16]+v['production'].ravel(),y[:16]]
   ode=solve_ivp(rhs,(0,dt),np.r_[v['old'],np.zeros(16)],method='DOP853',rtol=1e-13,atol=1e-17);check(ode.success and np.allclose(v['end'].ravel(),ode.y[:16,-1],rtol=1e-11,atol=1e-16) and np.allclose(v['mean'].ravel(),ode.y[16:,-1]/dt,rtol=1e-11,atol=1e-16),'independent ODE endpoint and mean')
   check(np.max(abs(k.ravel()-v['rate'].ravel()*ode.y[16:,-1]/dt)/np.maximum(k.ravel(),v['rate'].ravel()*ode.y[16:,-1]/dt))<=crit['root_absolute'],'independent ODE constitutive root')
   width=a['dzw'].astype(L).copy();width[-1]/=2;wv=a['area_t'][r][...,None].astype(L)*width;h=a['dzt'].astype(L);n=v['nmid'].astype(L);mean=v['mean'].astype(L);end=v['end'].astype(L);old=a['tke'][r][:,:,:,t0].astype(L)
   work=L(dt)*k.astype(L)*n;work[...,-1]=0;bgwork=L(dt)*v['extra'].astype(L)*n;heat=L(dt)*v['gamma'].astype(L)*mean;flow=(L(dt)*v['transport'].astype(L)@mean.ravel()).reshape(2,2,4)
   balance=old+L(dt)*v['production'].astype(L)+flow-end-work-heat;scale=np.max(old+L(dt)*v['production'].astype(L)+np.maximum(flow,0));bank=float(np.max(abs(balance))/scale);check(bank<=crit['bank_relative_eps']*eps,'original per-interface physical bank identity')
   bg=a['research_background_energy'][r].astype(L)-bgwork;check(np.all(bg>=0) and np.all(bg[...,:3]>0),'ample finite background budget remains feasible')
   cap=np.minimum(-a['zw'].astype(L)+a['dzw'].astype(L)/2,a['ht'][r][...,None].astype(L)+a['zw'].astype(L));fraction=float(np.max(np.sqrt(2*mean/n)/cap));check(fraction<crit['maximum_internal_cap_fraction'],'inactive mixing-length cap')
   pe=np.zeros((2,2),dtype=L);boundary=np.zeros_like(pe);ke=np.zeros_like(pe);bound=L(0)
   for i in range(2):
    for j in range(2):
     vol=L(a['area_t'][i+2,j+2])*h;z=a['zt'].astype(L);pre_t=v['pre']['temp'][i,j].astype(L);pre_s=v['pre']['salt'][i,j].astype(L);new_t=v['temp'][i,j].astype(L);new_s=v['salt'][i,j].astype(L)
     pe[i,j]=rho*g*np.sum((-L(1.67e-4)*(new_t-pre_t)+L(.78e-3)*(new_s-pre_s))*vol*z);boundary[i,j]=-rho*g*L(1.67e-4)*z[-1]*L(dt)*L(a['forc_temp_surface'][i+2,j+2])*L(a['area_t'][i+2,j+2])
     for name,new,pre in [('temp',new_t,pre_t),('salt',new_s,pre_s)]:
      f=L(dt)*L(a['area_t'][i+2,j+2])*L(a['forc_'+name+'_surface'][i+2,j+2]);check(abs(np.sum((new-pre)*vol)-f)<=L(crit['inventory_relative'])*max(1,abs(np.sum(pre*vol))),'original forced tracer inventory')
     check(abs(pe[i,j]-boundary[i,j]-rho*np.sum((work[i,j]+bgwork[i,j])*wv[i,j]))<=L(crit['PE_recovery_bound_J'])/4,'original actual CNmixing PE work')
     old_u=a['u'][i+2,j+2,:,t0].astype(L);new_u=v['u'][i,j].astype(L);face_vol=L(a['area_u'][i+2,j+2])*h;ke[i,j]=rho/2*np.sum((new_u-old_u)*(new_u+old_u)*face_vol)
     ke0,ke1=[rho/2*np.sum(u**2*face_vol) for u in (old_u,new_u)];pe0=rho*g*np.sum((-L(1.67e-4)*(a['temp'][i+2,j+2,:,t0].astype(L)-L(9.85))+L(.78e-3)*(a['salt'][i+2,j+2,:,t0].astype(L)-35))*vol*z)
     terms=[ke0,ke1,pe0,pe0+pe[i,j],rho*np.sum(old[i,j]*wv[i,j]),rho*np.sum(end[i,j]*wv[i,j]),rho*L(dt)*np.sum(v['production'][i,j].astype(L)*wv[i,j]),rho*np.sum(work[i,j]*wv[i,j]),rho*np.sum(heat[i,j]*wv[i,j]),rho*np.sum(a['research_background_energy'][i+2,j+2].astype(L)*wv[i,j]),rho*np.sum(bg[i,j]*wv[i,j]),rho*np.sum(bgwork[i,j]*wv[i,j]),boundary[i,j]];bound+=500*eps*(sum(abs(t) for t in terms)+1)
   global_balance=np.sum(ke+pe-boundary)+rho*np.sum((end-old+bg-a['research_background_energy'][r].astype(L)+heat)*wv);check(abs(global_balance)<=bound,'original global friction/mixing/TKE/background/heat recovery')
   if mode=='omitted':
    check(np.allclose(k,kref,rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']) and np.allclose(v['temp'],b['temp'][r][:,:,:,t1],rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']) and np.allclose(v['end'],b['tke'][r][:,:,:,t1],rtol=1e-11,atol=1e-16),'no-advection coupled reference reproduces actual native point')
   result['solutions'].append(dict(label=entry['label'],mode=mode,solver_success=bool(solved.success),solver_message=str(solved.message),root_residual=actual_root,maximum_physical_bank_relative_error=bank,maximum_internal_cap_fraction=fraction,global_energy_residual_J=float(global_balance),original_global_recovery_bound_J=float(bound),mixing_work_J=float(rho*np.sum(work*wv)),source_J=float(rho*L(dt)*np.sum(v['production'].astype(L)*wv)),heat_J=float(rho*np.sum(heat*wv)),minimum_physical_energy=float(end.min()),maximum_viscosity_shift_fraction=float(np.max(abs(k-kref)/kref)),viscosity=k.tolist()))
 lookup=lambda label,mode:next(v for v in result['solutions'] if v['label']==label and v['mode']==mode);responses={mode:lookup('useful',mode)['mixing_work_J']-lookup('baseline',mode)['mixing_work_J'] for mode in ('omitted','native_upwind')}
 check(len(result['solutions'])==4,'frozen four coupled reference solutions');result.update(status='verified',coupled_positive_reference_exists=True,first_interval_circulation_responses_J=responses,reference_transport_response_shift_J=responses['native_upwind']-responses['omitted'],decision='Positive conservative transport can be recoupled at the original two inputs; a separately scoped native implementation and derivatives are now testable.',scope='Four independent local coupled roots near actual first-interval native viscosities, at baseline and original+.001circulation control, with/without native upwind spatial generator. Exact coupled moments replace native explicit ABtransport timing as a separate research formulation. No global uniqueness, native implementation, derivative, spatial/time accuracy or physical-adoption claim.')
try:
 run()
except Exception:
 result.update(status='failed',error=traceback.format_exc())
finally:
 result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START);OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','residual_evaluations','coupled_positive_reference_exists','first_interval_circulation_responses_J','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
