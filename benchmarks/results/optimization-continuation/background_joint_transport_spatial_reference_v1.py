"""Fixed-domain first-interval spatial screen using a nonnegative smooth energy field."""
from pathlib import Path
import ast,hashlib,json,time,traceback
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from scipy.optimize import root
B=Path(__file__).resolve().parent
SP=B/'background-joint-transport-spatial-reference-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'background-joint-transport-spatial-reference-v1.json';assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,native_steps=0,AD_calls=0,local_roots=0,residual_evaluations=0,solutions=[])
def ref(p):
 p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])==item,item['path'];return Path(item['path'])
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def check(okay,name):
 result['checks']+=1;assert bool(okay),name

def stratification(temp,salt,d,g):
 n=g*(1.67e-4*np.diff(temp,axis=-1)-.78e-3*np.diff(salt,axis=-1))/d[:-1];return np.concatenate((n,n[...,-1:]),axis=-1)

def fixture(a,base,nx,control,s):
 t=int(a['tau']);h=a['dzt'];d=a['dzw'];width=d.copy();width[-1]/=2;length=2*float(a['dxt'][2]);dx=length/nx;cross=2*float(a['dyt'][2]);xf=np.arange(nx)*dx;xc=xf-dx/2
 # Positive squared sine: c*d=pi/2,c*c+d*d/2=3. Half-domain averages are exactly1and5.
 c=np.sqrt((3+np.sqrt(9-np.pi**2/2))/2);q=np.pi/(2*c);average=c*c+2*c*q*np.sinc(1/nx)*np.sin(2*np.pi*xc/length)+q*q/2*(1-np.sinc(2/nx)*np.cos(4*np.pi*xc/length))
 profile=a['tke'][2,2,:,t];energy=average[:,None]*profile
 u0=base['u'][2,2,:,t];mode=a['u'][2,2,:,t]-u0;harmonic=np.cos(2*np.pi*xf/length);u=u0+control*harmonic[:,None]*mode
 w=np.cumsum(-h*(u-np.roll(u,1,axis=0))/dx,axis=-1)
 uw=np.zeros_like(u);uw[:,:-1]=.5*(u[:,1:]*h[1:]+u[:,:-1]*h[:-1])/width[:-1];uw[:,0]+=.5*u[:,0]*h[0]/width[0];uw[:,-1]=.5*u[:,-1]*h[-1]/width[-1]
 ww=np.cumsum(-width*(uw-np.roll(uw,1,axis=0))/dx,axis=-1)
 temp=np.broadcast_to(a['temp'][2,2,:,t],(nx,4)).copy();salt=np.broadcast_to(a['salt'][2,2,:,t],(nx,4)).copy()
 def tracer_tendency(theta):
  east=.5*(theta+np.roll(theta,-1,axis=0))*u;top=np.zeros_like(theta);top[:,:-1]=.5*(theta[:,:-1]+theta[:,1:])*w[:,:-1]
  return -(east-np.roll(east,1,axis=0))/dx-(top-np.concatenate((np.zeros((nx,1)),top[:,:-1]),axis=-1))/h
 advection={name:tracer_tendency(value) for name,value in [('temp',temp),('salt',salt)]};pre={name:value+s['dt_mom']*(1.5+s['AB_eps'])*advection[name] for name,value in [('temp',temp),('salt',salt)]}
 npre=stratification(pre['temp'],pre['salt'],d,s['grav']);volume=np.broadcast_to(dx*cross*width,(nx,4)).copy();up=np.zeros((nx*4,nx*4));center=np.zeros_like(up)
 def face(left,right,speed,area):
  flux=speed*area
  donor,receiver,amount=(left,right,flux) if flux>=0 else (right,left,-flux)
  flat=volume.ravel();up[donor,donor]-=amount/flat[donor];up[receiver,donor]+=amount/flat[receiver]
  for column in (left,right):center[left,column]-=flux/(2*flat[left]);center[right,column]+=flux/(2*flat[right])
 for i in range(nx):
  for k in range(4):face(4*i+k,4*((i+1)%nx)+k,uw[i,k],cross*width[k])
  for k in range(3):face(4*i+k,4*i+k+1,ww[i,k],dx*cross)
 bank=np.broadcast_to(a['research_background_energy'][2,2],(nx,4)).copy();forcing={n:np.full(nx,a['forc_'+n+'_surface'][2,2]) for n in ('temp','salt')}
 return dict(nx=nx,dx=dx,cross=cross,h=h,d=d,width=width,u=u,u_background=u0,u_mode=control*harmonic[:,None]*mode,w=w,uw=uw,ww=ww,temp=temp,salt=salt,energy=energy,pre=pre,npre=npre,advection=advection,up=up,center=center,volume=volume,bank=bank,forcing=forcing,average=average,positive_continuum_minimum=float((c-q)**2))

def evaluate(data,s,k):
 nx=data['nx'];h=data['h'];d=data['d'];width=data['width'];dt=s['dt_mom'];extra=np.r_[np.full(3,2e-5),0.]
 temp=cn(data['pre']['temp'],k+extra,h,d,dt,data['forcing']['temp']);saltref=data['pre']['salt'][:,:1];salt=cn(data['pre']['salt']-saltref,k+extra,h,d,dt,data['forcing']['salt'])+saltref
 nmid=(data['npre']+stratification(temp,salt,d,s['grav']))/2;rate=s['c_k']*np.sqrt(2/nmid);gamma=s['c_eps']*np.sqrt(nmid/2)
 ku=.5*(k+np.roll(k,-1,axis=0));u=cn(data['u'],ku,h,d,dt);gradient=np.diff(.5*(data['u']+u),axis=-1)/d[:-1];diss=np.concatenate((ku[:,:3]*gradient**2,np.zeros((nx,1),dtype=k.dtype)),axis=-1);production=.5*(diss+np.roll(diss,1,axis=0))
 transport=data['up'].astype(k.dtype).copy()
 for i in range(nx):
  for level in range(3):
   coefficient=s['alpha_tke']*.5*(k[i,level]+k[i,level+1])/h[level+1];left,right=4*i+level,4*i+level+1;transport[left,left]-=coefficient/width[level];transport[left,right]+=coefficient/width[level];transport[right,right]-=coefficient/width[level+1];transport[right,left]+=coefficient/width[level+1]
 loss=gamma+np.concatenate((rate[:,:3]*nmid[:,:3],np.zeros((nx,1),dtype=k.dtype)),axis=-1);matrix=transport-np.diag(loss.ravel());n=4*nx;augmented=np.zeros((2*n+1,2*n+1),dtype=k.dtype);augmented[:n,:n]=matrix;augmented[:n,-1]=production.ravel();augmented[n:2*n,:n]=np.eye(n)
 values=expm(dt*augmented)@np.r_[data['energy'].ravel(),np.zeros(n),1.];end=values[:n].reshape(nx,4);mean=values[n:2*n].reshape(nx,4)/dt
 return dict(temp=temp,salt=salt,nmid=nmid,rate=rate,gamma=gamma,u=u,production=production,transport=transport,matrix=matrix,end=end,mean=mean,target=rate*mean,extra=extra)

def physical(data,s,k,value,crit):
 nx=data['nx'];dt=LD(s['dt_mom']);rho=LD(s['rho_0']);g=LD(s['grav']);eps=LD(np.finfo(float).eps);wv=data['volume'].astype(LD);h=data['h'].astype(LD);n=value['nmid'].astype(LD);mean=value['mean'].astype(LD);end=value['end'].astype(LD);old=data['energy'].astype(LD)
 actual_root=float(np.max(abs(k-value['target'])/np.maximum(k,value['target'])));check(actual_root<=crit['root_absolute'],'original coupled constitutive root')
 check(np.all(end>=0) and np.all(mean>=0) and np.all(n>0) and np.all(k>=0) and np.max(k)<s['kappaM_max'],'positive stable local coupled solution and inactive viscosity bound')
 count=nx*4
 def rhs(t,y):return np.r_[value['matrix']@y[:count]+value['production'].ravel(),y[:count]]
 ode=solve_ivp(rhs,(0,float(dt)),np.r_[old.ravel().astype(float),np.zeros(count)],method='DOP853',rtol=1e-13,atol=1e-17);ode_mean=ode.y[count:,-1].reshape(nx,4)/dt
 check(ode.success and np.allclose(end.ravel(),ode.y[:count,-1],rtol=1e-11,atol=1e-16) and np.allclose(mean,ode_mean,rtol=1e-11,atol=1e-16),'independent ODEendpoint/mean moments')
 ode_root=float(np.max(abs(k-value['rate']*ode_mean)/np.maximum(k,value['rate']*ode_mean)));check(ode_root<=crit['root_absolute'],'independent ODEconstitutive root')
 work=dt*k.astype(LD)*n;work[:,-1]=0;bgwork=dt*value['extra'].astype(LD)*n;heat=dt*value['gamma'].astype(LD)*mean;flow=(dt*value['transport'].astype(LD)@mean.ravel()).reshape(nx,4)
 defect=old+dt*value['production'].astype(LD)+flow-end-work-heat;scale=np.max(old+dt*value['production'].astype(LD)+np.maximum(flow,0));bank_error=float(np.max(abs(defect))/scale);check(bank_error<=crit['bank_relative_eps']*eps,'original per-interface bank identity')
 bg=data['bank'].astype(LD)-bgwork;check(np.all(bg>=0) and np.all(bg[:,:3]>0),'original finite background remains ample')
 limits=np.minimum(-CONSTANTS['zw'].astype(LD)+data['d'].astype(LD)/2,LD(CONSTANTS['depth'])+CONSTANTS['zw'].astype(LD));nold=stratification(data['temp'],data['salt'],data['d'],s['grav']).astype(LD);cap=float(max(np.max(np.sqrt(2*old/nold)/limits),np.max(np.sqrt(2*mean/n)/limits)));check(cap<crit['maximum_internal_cap_fraction'],'original inactive length caps')
 pe=np.zeros(nx,dtype=LD);boundary=np.zeros(nx,dtype=LD);ke=np.zeros(nx,dtype=LD);bound=LD(0);area=LD(data['dx'])*LD(data['cross']);z=CONSTANTS['zt'].astype(LD)
 for i in range(nx):
  vol=area*h;pre_t=data['pre']['temp'][i].astype(LD);pre_s=data['pre']['salt'][i].astype(LD);new_t=value['temp'][i].astype(LD);new_s=value['salt'][i].astype(LD)
  pe[i]=rho*g*np.sum((-LD(1.67e-4)*(new_t-pre_t)+LD(.78e-3)*(new_s-pre_s))*vol*z);boundary[i]=-rho*g*LD(1.67e-4)*z[-1]*dt*LD(data['forcing']['temp'][i])*area
  for name,new,pre in [('temp',new_t,pre_t),('salt',new_s,pre_s)]:
   forcing=dt*LD(data['forcing'][name][i])*area;check(abs(np.sum((new-pre)*vol)-forcing)<=LD(crit['inventory_relative'])*max(1,abs(np.sum(pre*vol))),'original forced tracer inventory')
  check(abs(pe[i]-boundary[i]-rho*np.sum((work[i]+bgwork[i])*wv[i]))<=LD(crit['PE_recovery_bound_J'])/nx,'original mixing PEwork recovery allocated by volume')
  u0=data['u'][i].astype(LD);u1=value['u'][i].astype(LD);ke[i]=rho/2*np.sum((u1-u0)*(u1+u0)*vol);ke0=rho/2*np.sum(u0**2*vol);ke1=rho/2*np.sum(u1**2*vol)
  pe0=rho*g*np.sum((-LD(1.67e-4)*(data['temp'][i].astype(LD)-LD(9.85))+LD(.78e-3)*(data['salt'][i].astype(LD)-35))*vol*z)
  terms=[ke0,ke1,pe0,pe0+pe[i],rho*np.sum(old[i]*wv[i]),rho*np.sum(end[i]*wv[i]),rho*dt*np.sum(value['production'][i].astype(LD)*wv[i]),rho*np.sum(work[i]*wv[i]),rho*np.sum(heat[i]*wv[i]),rho*np.sum(data['bank'][i].astype(LD)*wv[i]),rho*np.sum(bg[i]*wv[i]),rho*np.sum(bgwork[i]*wv[i]),boundary[i]];bound+=500*eps*(sum(abs(v) for v in terms)+1)
 balance=np.sum(ke+pe-boundary)+rho*np.sum((end-old+bg-data['bank'].astype(LD)+heat)*wv);check(abs(balance)<=bound,'original global friction/mixing/TKE/background/heat recovery')
 source=rho*dt*np.sum(value['production'].astype(LD)*wv);check(abs(np.sum(ke)+source)<=bound,'original CNkinetic/source recovery')
 ode_work=dt*value['rate'].astype(LD)*ode_mean.astype(LD)*n;ode_work[:,-1]=0;mixing=float(rho*np.sum(work*wv));ode_error=float(abs(rho*np.sum((ode_work-work)*wv)));check(ode_error<=SPEC['maximum_ODE_work_discrepancy_J'],'effect-relative independent ODEwork accuracy')
 def movement(operator):return float(rho*dt/2*np.sum(abs(operator.astype(LD)@old.ravel())*wv.ravel()))
 return dict(root_residual=actual_root,ODE_root_residual=ode_root,physical_bank_relative_error=bank_error,maximum_internal_cap_fraction=cap,global_energy_residual_J=float(balance),original_global_recovery_bound_J=float(bound),mixing_work_J=mixing,ODE_work_discrepancy_J=ode_error,source_J=float(source),upwind_exchange_J=movement(data['up']),centered_exchange_J=movement(data['center']),upwind_diffusive_exchange_J=movement(data['up']-data['center']),initial_energy_J=float(rho*np.sum(old*wv)),initial_circulation_mode_kinetic_energy_J=float(rho/2*np.sum(data['u_mode'].astype(LD)**2*area*h)),minimum_initial_energy=float(old.min()),minimum_endpoint_energy=float(end.min()),viscosity=k.tolist())

def run():
 global CONSTANTS
 checked(SPEC['producer']);native=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(native['specification']).read_text());check(native['status']=='measured' and json.loads(checked(SPEC['physical_verification']).read_text())['two_point_native_joint_transport_admitted'],'verified original native two-point input')
 source=checked(SPEC['cn_helper']);node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='cn');exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),globals())
 s=native['settings'];crit=primary['physical_criteria'];base=read(SPEC['unperturbed_initial']);first=read(native['cases'][0]['initial']);CONSTANTS=dict(zt=first['zt'],zw=first['zw'],depth=first['ht'][2,2]);t=int(first['tau']);eps=LD(np.finfo(float).eps)
 check(np.all(first['v']==0) and all(np.array_equal(first[n][2:4,2],first[n][2:4,3]) for n in ('u','w','temp','salt','tke','Nsqr')),'exact ysymmetry permits conservative two-row reduction')
 check(np.all(first['tke'][3,2,:,t]==5*first['tke'][2,2,:,t]) and np.all(first['tke'][2:4,2:4,1,t]==0),'actual1to5contrast and empty initial energy interface preserved')
 check(all(np.all(first['d'+n][...,int(first['taum1'])]==0) for n in ('temp','salt')),'zero original preceding advection history')
 for nx in SPEC['resolutions']:
  for entry,control in zip(native['cases'],SPEC['controls'],strict=True):
   a,b=read(entry['initial']),read(entry['endpoint']);data=fixture(first,base,nx,control,s);volume=data['volume'].astype(LD).ravel();operator=data['up'].astype(LD)
   check(np.all(data['energy']>=0) and data['positive_continuum_minimum']>0,'nonnegative resolved field and positive smooth horizontal factor')
   check(abs(np.mean(data['average'])-3)<=500*eps*3,'analytic averages preserve total initial turbulent energy')
   check(np.max(abs(volume@operator))<=500*eps*np.max(volume@abs(operator)) and np.all(operator-np.diag(np.diag(operator))>=0),'conservative positive donor-face transport')
   check(np.max(abs(data['ww'][:,-1]))<=500*eps*np.max(abs(data['ww'])),'closed initial Wgrid integrated transport')
   if nx==2:
    for name in ('u','w','temp','salt','energy'):
     saved=a['tke' if name=='energy' else name][2:4,2,:,int(a['tau'])];check(np.allclose(data[name],saved,rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']),'coarse original '+name+' reproduction')
    for name in ('temp','salt'):check(np.allclose(data['advection'][name],b['d'+name][2:4,2,:,int(a['tau'])],rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']),'coarse independent tracer advection')
    indices=np.r_[np.arange(4),np.arange(8,12)];saved=read(entry['transport_generator'])['generator'][np.ix_(indices,indices)]
    check(np.max(abs(data['up']-saved))<=500*eps*np.max(abs(saved)),'coarse native reduced operator reproduced')
    guess=b['kappaM'][2:4,2]
   else:
    coarse=next(q for q in result['solutions'] if q['nx']==2 and q['control']==control);kg=np.array(coarse['viscosity']);xp=np.array([-50000.,50000.]);xc=(np.arange(nx)-.5)*data['dx'];guess=np.stack([np.interp(xc,xp,kg[:,j],period=2*float(first['dxt'][2])) for j in range(4)],axis=-1)
   result['local_roots']+=1;check(result['local_roots']<=SPEC['budget']['maximum_local_roots'],'frozen root count')
   def residual(z):
    result['residual_evaluations']+=1;assert result['residual_evaluations']<=SPEC['budget']['maximum_residual_evaluations'],'residual evaluation cap'
    k=guess*z.reshape(nx,4);v=evaluate(data,s,k);return ((k-v['target'])/guess).ravel()
   def jacobian(z):
    columns=[]
    for axis in range(nx*4):point=z.astype(complex);point[axis]+=1j*1e-20;columns.append(residual(point).imag/1e-20)
    return np.stack(columns,axis=1)
   solved=root(residual,np.ones(nx*4),jac=jacobian,method='hybr',options=dict(xtol=1e-11,maxfev=64));k=guess*solved.x.reshape(nx,4);v=evaluate(data,s,k);summary=physical(data,s,k,v,crit)
   if nx==2:
    check(np.allclose(k,b['kappaM'][2:4,2],rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']) and np.allclose(v['temp'],b['temp'][2:4,2,:,int(b['tau'])],rtol=crit['native_equation_rtol'],atol=crit['native_equation_atol']) and np.allclose(v['end'],b['tke'][2:4,2,:,int(b['tau'])],rtol=1e-11,atol=1e-16),'coarse native coupled root/tracer/energy endpoint reproduction')
    reference=next(q for q in json.loads(checked(SPEC['reference']).read_text())['solutions'] if q['label']==entry['label'] and q['mode']=='native_upwind');check(abs(summary['mixing_work_J']-reference['mixing_work_J'])<=SPEC['maximum_coarse_work_discrepancy_J'],'coarse actual work reproduced below effect budget')
   result['solutions'].append(dict(nx=nx,control=control,label=entry['label'],solver_success=bool(solved.success),**summary))
   OUT.write_text(json.dumps(result,indent=2)+'\n')
 effects={nx:next(q for q in result['solutions'] if q['nx']==nx and q['control']==1.001)['mixing_work_J']-next(q for q in result['solutions'] if q['nx']==nx and q['control']==1.)['mixing_work_J'] for nx in SPEC['resolutions']};prediction=SPEC['frozen_coarse_prediction_J'];shift=effects[4]-effects[2];fraction=abs(shift)/abs(prediction);passed=bool(fraction<=SPEC['maximum_spatial_response_fraction'])
 result.update(status='verified',spatial_screen_passed=passed,first_interval_responses_J=effects,response_shift_J=shift,spatial_shift_fraction_of_frozen_prediction=fraction,maximum_spatial_response_fraction=SPEC['maximum_spatial_response_fraction'],decision='This one declared smooth continuation passes the paired spatial screen; further resolution and native validation remain required.' if passed else 'The coarse response fails the paired spatial screen for a nonnegative smooth continuation reproducing its exact original averages. Park spatial interpretation before longer native work.',scope='Four local reference roots,2and4periodic xcells, same domain/ydepth, one original first-interval horizon and circulation control. Exactly empty original energy level retained. A positive squared-sine horizontal field matches the actual1to5cell-averagecontrast; one continuation is not uniquely identified by2cells. Incoming velocity is a fixed smooth face harmonic, so resolved kinetic-energy quadrature is allowed to expose aliasing; no control renormalization. No native finer grid, derivative, continuum, long-horizon or adoption claim.')
try:run()
except Exception:result.update(status='failed',error=traceback.format_exc())
finally:
 result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START);OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','local_roots','residual_evaluations','spatial_screen_passed','first_interval_responses_J','spatial_shift_fraction_of_frozen_prediction','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
