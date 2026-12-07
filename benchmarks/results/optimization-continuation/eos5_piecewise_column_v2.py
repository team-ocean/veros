"""Event-resolved piecewise-affine integration of the uncapped native column law."""
import numpy as np
from eos5_increment_column_v1 import increment
L=np.longdouble
def prepare(data,mu,kh,s,method='DOP853',observer=None):
    T,S,U,V,h,d,bg=(data[n] for n in ('T','S','U','V','h','d','bg'));n=len(h);source_dt=s['dt_mom'];ratio=s['dt_tracer']/source_dt;rho=s['rho_0'];L=np.longdouble
    dt,th,tl=increment(T,kh,h,d,s['dt_tracer']);ds,sh,sl=increment(S,kh,h,d,s['dt_tracer']);du,uh,ul=increment(U,mu,h,d,source_dt);dv,vh,vl=increment(V,mu,h,d,source_dt);N1=data['stability'](T.astype(L)+dt,S.astype(L)+ds);N=(data['N0']+N1)/2
    if not np.all(N>0):raise ValueError('nonstable actual midpoint')
    M=np.zeros(n);M[:-1]=np.asarray((np.diff(U.astype(L)+du/2)**2+np.diff(V.astype(L)+dv/2)**2)/d[:-1].astype(L)**2,dtype=float);source0=M*s['kappaM_min']+data['eke_rate'];denominator=ratio*bg[:-1]*N[:-1];fraction=min(1.,float(np.min(source0[:-1]/denominator)))
    if fraction<1:fraction*=1-8*np.finfo(float).eps
    Q=np.zeros((n,n));width=data['width']
    for j in range(n-1):
        c=s['alpha_tke']*.5*(mu[j]+mu[j+1])/h[j+1];Q[j,j]-=c/width[j];Q[j,j+1]+=c/width[j];Q[j+1,j]+=c/width[j+1];Q[j+1,j+1]-=c/width[j+1]
    return locals()

def propagate(A,b,E,t):
    n=len(E);I=np.eye(n,dtype=L);t=L(t);norm=float(np.max(np.sum(abs(A),axis=1))*abs(t));scale=max(0,int(np.ceil(np.log2(max(norm/.25,1)))));step=t/L(2**scale);X=A*step;term=I.copy();P=I.copy();C=I.copy();D=I/2
    for k in range(1,40):
        term=term@X/k;P+=term;C+=term/(k+1);D+=term/((k+1)*(k+2))
        if np.max(abs(term))<np.finfo(L).eps/100:break
    else:raise ValueError('matrix series did not resolve')
    C*=step;D*=step*step
    for _ in range(scale):P,C,D=P@P,C+P@C,2*D+C@C
    return P@E+C@b,C@E+D@b
def conditional(data,mu,kh,s,method=None,observer=None):
    z=prepare(data,mu,kh,s);n=z['n'];N=z['N'].astype(L);Q=z['Q'].astype(L);M=z['M'].astype(L);bg=z['bg'].astype(L);fraction=L(z['fraction']);ratio=L(z['ratio']);a=L(s['c_k'])*np.sqrt(2/N);gamma=L(s['c_eps'])*np.sqrt(N/2);energy=np.asarray(data['energy'],dtype=L).copy();initial=energy.copy();width=data['width'];floor=L(s['kappaM_min']);Pr=L(10);critical=floor/a;thermal=Pr*bg/a
    if not (np.all(energy>0) and np.all(6.6*N/1e-12>=10) and np.all(data['previous_source']==0)):raise ValueError('piecewise freshPr10/positiveenergy assumptions fail')
    if not (np.max(np.sqrt(2*energy/N))<np.min(data['h']) and np.max(a*energy)<s['kappaM_max']):raise ValueError('geometriclength or viscositycap active')
    active=energy>critical;above=energy>thermal;above[-1]=False;total=L(s['dt_mom']);elapsed=L(0);mean=np.zeros(n,dtype=L);mean_mu=mean.copy();mean_kh=mean.copy();heat=mean.copy();segments=[];path=[energy.copy()];times=[elapsed]
    for segment in range(28):
        mu_slope=np.where(active,a,0);mu_const=np.where(active,0,floor);kh_slope=np.where(above,a/Pr,(1-fraction)*a/Pr);kh_const=np.where(above,0,fraction*bg);kh_slope[-1]=kh_const[-1]=0;A=Q+np.diag(M*mu_slope-ratio*N*kh_slope-gamma);b=M*mu_const+data['eke_rate'].astype(L)-ratio*N*kh_const;derivative=A@energy+b
        if np.any(derivative>0):raise ValueError('monotone decreasing branch not certified')
        remaining=total-elapsed;end,integral=propagate(A,b,energy,remaining);pending=[(i,critical[i]) for i in range(n) if active[i]]+[(i,thermal[i]) for i in range(n-1) if above[i]]
        def gap(point):return min((point[i]-threshold)/threshold for i,threshold in pending)
        crossing=bool(pending) and gap(end)<0
        if crossing:
            lo,hi=L(0),remaining
            for _ in range(80):
                mid=(lo+hi)/2
                if mid==lo or mid==hi:break
                point,_=propagate(A,b,energy,mid)
                if gap(point)>=0:lo=mid
                else:hi=mid
            duration=(lo+hi)/2;end,integral=propagate(A,b,energy,duration)
        else:duration=remaining
        if np.any(end<0):raise ValueError('negative piecewise physicalenergy')
        segments.append(dict(dt=duration,A=A,b=b,mu_active=active.copy(),heat_above=above.copy(),energy_start=energy.copy(),energy_end=end.copy(),integral=integral.copy()));mean+=integral;mean_mu+=mu_slope*integral+mu_const*duration;mean_kh+=kh_slope*integral+kh_const*duration;heat+=gamma*integral;elapsed+=duration;energy=end;times.append(elapsed);path.append(energy.copy())
        if not crossing:break
        tolerance=128*np.finfo(L).eps;old_count=int(np.sum(active)+np.sum(above));active&=energy>critical*(1+tolerance);above[:-1]&=energy[:-1]>thermal[:-1]*(1+tolerance)
        if int(np.sum(active)+np.sum(above))>=old_count:raise ValueError('event transition unresolved without changing physicalenergy')
    else:raise ValueError('piecewise segment cap')
    if not np.all(np.sqrt(2*energy/N)>s['mxl_min']):raise ValueError('minimumlength segment active')
    result={k:v for k,v in z.items() if k in ('N','N1','M','Q','source0','dt','ds','du','dv','th','tl','sh','sl','uh','ul','vh','vl')};result.update(end=energy,mean=mean/total,mean_mu=mean_mu/total,mean_kh=mean_kh/total,heat=heat/total,fraction=float(fraction),stage_minimum=float(np.min(path)),times=np.array(times),energy_path=np.array(path),deltaT=z['dt'],deltaS=z['ds'],deltaU=z['du'],deltaV=z['dv'],Nnew=z['N1'],segment_dt=np.array([x['dt'] for x in segments]),segment_mu_active=np.array([x['mu_active'] for x in segments]),segment_heat_above=np.array([x['heat_above'] for x in segments]),segment_integral=np.array([x['integral'] for x in segments]),segment_count=len(segments),critical_viscosity_energy=critical,critical_thermal_energy=thermal,initial_energy=initial,monotonicity_certified=True,rhs_calls=0)
    return result
