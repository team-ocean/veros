"""Positive source/consuming-work column with explicit multirate clocks."""
import numpy as np
from scipy.integrate import solve_ivp
from eos5_increment_column_v1 import increment
def length(energy,N,h,s):
    value=np.sqrt(2*energy/np.maximum(1e-12,N))
    for j in range(len(h)-2,-1,-1):value[j]=min(value[j],value[j+1]+h[j+1])
    value[-1]=min(value[-1],s['mxl_min']+h[-1]);value[0]=min(value[0],h[0])
    for j in range(1,len(h)):value[j]=min(value[j],value[j-1]+h[j])
    return np.maximum(value,s['mxl_min'])
def conditional(data,mu,kh,s,method='DOP853',observer=None):
    T,S,U,V,h,d,bg=(data[n] for n in ('T','S','U','V','h','d','bg'));n=len(h);source_dt=s['dt_mom'];ratio=s['dt_tracer']/source_dt;rho=s['rho_0'];L=np.longdouble
    dt,th,tl=increment(T,kh,h,d,s['dt_tracer']);ds,sh,sl=increment(S,kh,h,d,s['dt_tracer']);du,uh,ul=increment(U,mu,h,d,source_dt);dv,vh,vl=increment(V,mu,h,d,source_dt);N1=data['stability'](T.astype(L)+dt,S.astype(L)+ds);N=(data['N0']+N1)/2
    if not np.all(N>0):raise ValueError('nonstable actual midpoint')
    M=np.zeros(n);M[:-1]=np.asarray((np.diff(U.astype(L)+du/2)**2+np.diff(V.astype(L)+dv/2)**2)/d[:-1].astype(L)**2,dtype=float);source0=M*s['kappaM_min']+data['eke_rate'];denominator=ratio*bg[:-1]*N[:-1];fraction=min(1.,float(np.min(source0[:-1]/denominator)))
    if fraction<1:fraction*=1-8*np.finfo(float).eps
    Q=np.zeros((n,n));width=data['width']
    for j in range(n-1):
        c=s['alpha_tke']*.5*(mu[j]+mu[j+1])/h[j+1];Q[j,j]-=c/width[j];Q[j,j+1]+=c/width[j];Q[j+1,j]+=c/width[j+1];Q[j+1,j+1]-=c/width[j+1]
    minimum=[0.];calls=[0]
    def rhs(time,y):
        E=y[:n];minimum[0]=min(minimum[0],float(np.min(E)));calls[0]+=1
        if np.any(E<0):
            if observer:observer(dict(time=time,energy=E.copy(),fraction=fraction,N=N,M=M,mu=mu,kh=kh))
            raise ValueError('negative physical energy at an actual RK stage')
        root=np.sqrt(E);mxl=length(E,N,h,s);raw=np.minimum(s['kappaM_max'],s['c_k']*mxl*root);physical_mu=np.maximum(s['kappaM_min'],raw)
        # Fresh zero source history is the input to the native lagged Richardson rule.
        Ri=N/np.maximum(data['previous_source']/np.maximum(1e-12,raw),1e-12);Pr=np.maximum(1.,np.minimum(10.,6.6*Ri));turbulent=raw/Pr;thermal=turbulent+fraction*np.maximum(bg-turbulent,0);thermal[-1]=0;heat=s['c_eps']*root/mxl*E;change=Q@E+M*physical_mu+data['eke_rate']-ratio*thermal*N-heat
        return np.r_[change,E,physical_mu,thermal,heat]
    ode=solve_ivp(rhs,(0,source_dt),np.r_[data['energy'],np.zeros(4*n)],method=method,rtol=1e-13,atol=1e-17,max_step=source_dt/32)
    if not ode.success:raise ValueError(ode.message)
    end,mean,mean_mu,mean_kh,heat=(ode.y[j*n:(j+1)*n,-1] for j in range(5));mean,mean_mu,mean_kh,heat=(v/source_dt for v in (mean,mean_mu,mean_kh,heat))
    return dict(end=end,mean=mean,mean_mu=mean_mu,mean_kh=mean_kh,heat=heat,fraction=fraction,N=N,Nnew=N1,M=M,Q=Q,source0=source0,stage_minimum=minimum[0],rhs_calls=calls[0],times=ode.t,energy_path=ode.y[:n].T,deltaT=dt,deltaS=ds,deltaU=du,deltaV=dv,th=th,tl=tl,sh=sh,sl=sl,uh=uh,ul=ul,vh=vh,vl=vl)
