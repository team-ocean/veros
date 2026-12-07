"""Fixed-stratification capped TKEmoments coupled to frozen mean transport/source."""
import numpy as np
from scipy.integrate import solve_ivp

def conditional(data,s,k,cn,limits,method='DOP853'):
    nx=data['nx'];h=data['h'];d=data['d'];width=data['width'];dt=s['dt_mom'];extra=np.r_[np.full(3,2e-5),0.]
    temp=cn(data['pre']['temp'],k+extra,h,d,dt,data['forcing']['temp']);reference=data['pre']['salt'][:,:1];salt=cn(data['pre']['salt']-reference,k+extra,h,d,dt,data['forcing']['salt'])+reference
    n=s['grav']*(1.67e-4*np.diff(temp,axis=1)-.78e-3*np.diff(salt,axis=1))/d[:3];n=np.concatenate((n,n[:,-1:]),axis=1);mid=(n+data['npre'])/2
    face=(k+np.roll(k,-1,axis=0))/2;u=cn(data['u'],face,h,d,dt);gradient=np.diff((u+data['u'])/2,axis=1)/d[:3];stress=np.concatenate((face[:,:3]*gradient**2,np.zeros((nx,1))),axis=1);production=(stress+np.roll(stress,1,axis=0))/2
    transport=data['up'].astype(np.result_type(data['up'],k)).copy()
    for i in range(nx):
        for level in range(3):
            coefficient=s['alpha_tke']*(k[i,level]+k[i,level+1])/2/h[level+1];left,right=4*i+level,4*i+level+1;transport[left,left]-=coefficient/width[level];transport[left,right]+=coefficient/width[level];transport[right,right]-=coefficient/width[level+1];transport[right,left]+=coefficient/width[level+1]
    count=nx*4;work_n=mid.copy();work_n[:,-1]=0.;gamma=s['c_eps']*np.sqrt(mid/2)
    def rates(e):
        if np.any(e.real<0):raise ValueError('negative energy attempted in capped moment solver')
        root=np.sqrt(e);free_length=np.sqrt(2*e/mid);length=np.where(free_length.real<limits,free_length,limits);length=np.where(length.real>s['mxl_min'],length,s['mxl_min']);raw=s['c_k']*length*root;viscosity=np.where(raw.real<s['kappaM_max'],raw,s['kappaM_max']);damping=s['c_eps']*root/length
        if s['enable_tke_positive_diffusion']:damping=np.where(damping.real>gamma.real,damping,gamma)
        return viscosity,damping*e
    def rhs(t,y):
        energy=y[:count].reshape(nx,4);viscosity,heat=rates(energy);change=(transport@energy.ravel()).reshape(nx,4)+production-viscosity*work_n-heat
        return np.concatenate((change.ravel(),energy.ravel(),viscosity.ravel(),heat.ravel()))
    dtype=np.result_type(transport,mid);initial=np.r_[data['energy'].ravel().astype(dtype),np.zeros(3*count,dtype=dtype)];resolution=32 if method=='DOP853' else 128
    ode=solve_ivp(rhs,(0,dt),initial,method=method,rtol=1e-13,atol=1e-17,max_step=dt/resolution)
    assert ode.success;end=ode.y[:count,-1].reshape(nx,4);mean=ode.y[count:2*count,-1].reshape(nx,4)/dt;mean_k=ode.y[2*count:3*count,-1].reshape(nx,4)/dt;mean_heat=ode.y[3*count:,-1].reshape(nx,4)/dt
    path=ode.y[:count].T.reshape(-1,nx,4);free=np.sqrt(2*path/mid);cap=(free.real>limits);actual=np.maximum(s['mxl_min'],np.minimum(free.real,limits));rate_bound=np.max(actual/limits)
    return dict(temp=temp,salt=salt,nmid=mid,u=u,stress=stress,production=production,transport=transport,end=end,mean=mean,target=mean_k,heat=mean_heat,ODE_samples=ode.t.size,min_energy=float(path.real.min()),free_cap_ratio_max=float(np.max(free.real/limits)),actual_length_ratio_max=float(rate_bound),cap_active_initial_count=int(np.sum(cap[0])),cap_active_sample_count=int(np.sum(cap)),floor_active_initial_count=int(np.sum(free[0].real<s['mxl_min'])))
