"""Independent quadrature, face-flux and ODE oracle for the spatial reference."""
import numpy as np
from scipy.integrate import solve_ivp

def reconstruct(a,base,nx,control,s):
    tau=int(a['tau']);h=a['dzt'].astype(np.longdouble);d=a['dzw'].astype(np.longdouble);width=d.copy();width[-1]/=2;length=np.longdouble(2*a['dxt'][2]);dx=length/nx;cross=np.longdouble(2*a['dyt'][2]);face=np.arange(nx,dtype=np.longdouble)*dx;center=face-dx/2
    nodes,weights=np.polynomial.legendre.leggauss(32);points=center[:,None]+dx*nodes[None,:]/2;c=np.sqrt((3+np.sqrt(9-np.pi**2/2))/2);q=np.pi/(2*c)
    averages=np.sum((c+q*np.sin(2*np.pi*points/length))**2*weights,axis=1)/2;energy=averages[:,None]*a['tke'][2,2,:,tau].astype(np.longdouble)
    background=base['u'][2,2,:,tau].astype(np.longdouble);amplitude=(a['u'][2,2,:,tau]-base['u'][2,2,:,tau]).astype(np.longdouble);u=background+np.longdouble(str(control))*np.cos(2*np.pi*face/length)[:,None]*amplitude
    divergence=(u-np.roll(u,1,axis=0))/dx;vertical=-np.cumsum(divergence*h,axis=1)
    projection=np.zeros((4,4),dtype=np.longdouble);projection[0,0]=h[0]/width[0]
    for level in range(3):projection[level,level]+=(0 if level==0 else h[level]/(2*width[level]));projection[level,level+1]=h[level+1]/(2*width[level])
    projection[3,3]=h[3]/(2*width[3]);uw=u@projection.T;ww=-np.cumsum((uw-np.roll(uw,1,axis=0))/dx*width,axis=1)
    old={name:np.broadcast_to(a[name][2,2,:,tau],(nx,4)).astype(np.longdouble) for name in ('temp','salt')}
    def divergence_of_flux(east,top,thickness):
        return -(east-np.roll(east,1,axis=0))/dx-(top-np.pad(top[:,:-1],((0,0),(1,0))))/thickness
    pre={}
    for name,theta in old.items():
        east=u*(theta+np.roll(theta,-1,axis=0))/2;top=np.zeros_like(theta);top[:,:3]=vertical[:,:3]*(theta[:,:3]+theta[:,1:])/2;adv=divergence_of_flux(east,top,h)
        pre[name]=theta+np.longdouble(s['dt_mom'])*(np.longdouble('1.5')+np.longdouble(s['AB_eps']))*adv
    def upwind_tendency(field):
        east=uw*np.where(uw>=0,field,np.roll(field,-1,axis=0));top=np.zeros_like(field);top[:,:3]=ww[:,:3]*np.where(ww[:,:3]>=0,field[:,:3],field[:,1:]);return divergence_of_flux(east,top,width)
    n=4*nx;operator=np.stack([upwind_tendency(v.reshape(nx,4)).ravel() for v in np.eye(n,dtype=np.longdouble)],axis=1)
    return dict(nx=nx,h=h,d=d,width=width,dx=dx,cross=cross,old=old,pre=pre,energy=energy,u=u,operator=operator,area=dx*cross,volume=dx*cross*width,bank=np.broadcast_to(a['research_background_energy'][2,2],(nx,4)).astype(np.longdouble))

def verify_at_coefficient(a,base,entry,s,crit,cn,operator_mode='upwind'):
    L=np.longdouble;eps=L(np.finfo(float).eps);data=reconstruct(a,base,entry['nx'],entry['control'],s);k=np.asarray(entry['viscosity']);nx=data['nx'];h=data['h'];d=data['d'];width=data['width'];dt=L(s['dt_mom']);rho=L(s['rho_0']);g=L(s['grav']);extra=np.r_[np.full(3,2e-5),0.];checks=[]
    def check(okay,name):checks.append(name);assert bool(okay),name
    def ns(t,salt):
        v=g*(L(1.67e-4)*np.diff(t,axis=-1)-L(.78e-3)*np.diff(salt,axis=-1))/d[:3];return np.concatenate((v,v[:,-1:]),axis=1)
    # Dense CNuses the archived native-form oracle; field construction and TKEtransport/moments are separate calculations.
    temp=cn(np.asarray(data['pre']['temp'],float),k+extra,np.asarray(h,float),np.asarray(d,float),float(dt),np.full(nx,a['forc_temp_surface'][2,2]));salt0=np.asarray(data['pre']['salt'],float);saltref=salt0[:,:1];salt=cn(salt0-saltref,k+extra,np.asarray(h,float),np.asarray(d,float),float(dt),np.full(nx,a['forc_salt_surface'][2,2]))+saltref
    nmid=(ns(data['pre']['temp'],data['pre']['salt'])+ns(temp.astype(L),salt.astype(L)))/2;rate=L(s['c_k'])*np.sqrt(2/nmid);gamma=L(s['c_eps'])*np.sqrt(nmid/2)
    facek=(k+np.roll(k,-1,axis=0))/2;velocity=cn(np.asarray(data['u'],float),facek,np.asarray(h,float),np.asarray(d,float),float(dt));midpoint=(velocity.astype(L)+data['u'])/2;stress=np.zeros((nx,4),dtype=L);stress[:,:3]=facek[:,:3].astype(L)*(np.diff(midpoint,axis=1)/d[:3])**2;production=(stress+np.roll(stress,1,axis=0))/2
    def diffusive_tendency(field):
        flux=L(s['alpha_tke'])*(k[:,:3].astype(L)+k[:,1:].astype(L))/2*(field[:,1:]-field[:,:3])/h[1:];out=np.zeros_like(field);out[:,:3]+=flux/width[:3];out[:,1:]-=flux/width[1:];return out
    count=nx*4;diffusion=np.stack([diffusive_tendency(v.reshape(nx,4)).ravel() for v in np.eye(count,dtype=L)],axis=1);transport=diffusion+(data['operator'] if operator_mode=='upwind' else 0);loss=gamma.copy();loss[:,:3]+=rate[:,:3]*nmid[:,:3];matrix=transport-np.diag(loss.ravel())
    def rhs(t,y):return np.r_[np.asarray(matrix,float)@y[:count]+np.asarray(production.ravel(),float),y[:count]]
    ode=solve_ivp(rhs,(0,float(dt)),np.r_[np.asarray(data['energy'].ravel(),float),np.zeros(count)],method='DOP853',rtol=1e-13,atol=1e-17);check(ode.success,'independent ODEsuccessful');end=ode.y[:count,-1].reshape(nx,4).astype(L);mean=ode.y[count:,-1].reshape(nx,4).astype(L)/dt
    root=float(np.max(abs(k.astype(L)-rate*mean)/np.maximum(k,rate*mean)));check(root<=crit['root_absolute'],'independent flux/ODEcoupled root')
    check(np.all(data['energy']>=0) and np.all(end>=0) and np.all(mean>=0) and np.all(nmid>0) and np.all(k>=0) and np.max(k)<s['kappaM_max'],'original positive stable uncapped solution')
    work=dt*k.astype(L)*nmid;work[:,-1]=0;bgwork=dt*extra.astype(L)*nmid;heat=dt*gamma*mean;imported=(dt*transport@mean.ravel()).reshape(nx,4);defect=data['energy']+dt*production+imported-end-work-heat;scale=np.max(data['energy']+dt*production+np.maximum(imported,0));bank=float(np.max(abs(defect))/scale);check(bank<=crit['bank_relative_eps']*eps,'independent original bank identity')
    check(np.all(data['bank']-bgwork>=0),'independent finite background feasibility')
    limit=np.minimum(-a['zw'].astype(L)+d/2,L(a['ht'][2,2])+a['zw'].astype(L));cap=float(max(np.max(np.sqrt(2*data['energy']/ns(data['old']['temp'],data['old']['salt']))/limit),np.max(np.sqrt(2*mean/nmid)/limit)));check(cap<crit['maximum_internal_cap_fraction'],'independent original inactive caps')
    volume=data['area']*h;wv=data['volume'];z=a['zt'].astype(L);pe=rho*g*np.sum((-L(1.67e-4)*(temp-data['pre']['temp'])+L(.78e-3)*(salt-data['pre']['salt']))*volume*z);boundary=-rho*g*L(1.67e-4)*z[-1]*dt*L(a['forc_temp_surface'][2,2])*data['area']*nx
    check(abs(pe-boundary-rho*np.sum((work+bgwork)*wv))<=L(crit['PE_recovery_bound_J']),'independent original PEwork recovery')
    for name,final in [('temp',temp),('salt',salt)]:
        residual=np.sum((final-data['pre'][name])*volume,axis=1)-dt*L(a['forc_'+name+'_surface'][2,2])*data['area'];scale_inventory=np.maximum(1,abs(np.sum(data['pre'][name]*volume,axis=1)));check(np.all(abs(residual)<=L(crit['inventory_relative'])*scale_inventory),'independent original forced inventory')
    kinetic=rho/2*np.sum((velocity-data['u'])*(velocity+data['u'])*volume);global_balance=kinetic+pe-boundary+rho*np.sum((end-data['energy']-bgwork+heat)*wv);check(abs(global_balance)<=entry['original_global_recovery_bound_J'],'independent original global energy recovery')
    face_credit=rho*dt*np.sum(stress*wv);mapped_credit=rho*dt*np.sum(production*wv);check(abs(face_credit-mapped_credit)<=crit['bank_relative_eps']*eps*max(1,abs(face_credit)),'independent face-source conservative mapping')
    workj=float(rho*np.sum(work*wv));check(abs(workj-entry['mixing_work_J'])<=.01,'independent work agreement within declared .01J')
    return dict(nx=nx,control=entry['control'],checks=len(checks),maximum_root_residual=root,bank_relative_error=bank,global_energy_residual_J=float(global_balance),work_J=workj,work_difference_J=workj-entry['mixing_work_J'],minimum_initial_energy=float(data['energy'].min()),initial_energy_J=float(rho*np.sum(data['energy']*wv)))
