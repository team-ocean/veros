"""History-aware native Prandtl events for the free-length positive column."""
import numpy as np
from eos5_piecewise_column_v2 import prepare,propagate
from eos5_prandtl_affine_v1 import coefficients,thresholds
L=np.longdouble
def conditional(data,mu,kh,s,method=None,observer=None):
    z=prepare(data,mu,kh,s);n=z['n'];N=z['N'].astype(L);Q=z['Q'].astype(L);M=z['M'].astype(L);bg=z['bg'].astype(L);fraction=L(z['fraction']);ratio=L(z['ratio']);previous=np.asarray(data['previous_source'],dtype=L);energy=np.asarray(data['energy'],dtype=L).copy();initial=energy.copy();a=L(s['c_k'])*np.sqrt(2/N);gamma=L(s['c_eps'])*np.sqrt(N/2)
    if not (np.all(energy>0) and np.all(previous>=0) and np.all(L(6.6)*N/L(1e-12)>=10)):raise ValueError('positive/history/stratification assumptions fail')
    if not (np.max(np.sqrt(2*energy/N))<np.min(data['h']) and np.max(a*energy)<s['kappaM_max']):raise ValueError('geometriclength or viscositycap active')
    bounds=thresholds(N,previous,bg,s);indices=np.array([np.searchsorted(bounds[j],energy[j],side='left') for j in range(n)]);elapsed=L(0);total=L(s['dt_mom']);means=np.zeros((4,n),dtype=L);segments=[];times=[elapsed];path=[energy.copy()]
    for segment in range(4*n+1):
        probe=np.empty(n,dtype=L)
        for j in range(n):
            low=bounds[j][indices[j]-1] if indices[j]>0 else L(0);high=bounds[j][indices[j]] if indices[j]<len(bounds[j]) else np.inf;probe[j]=(low+high)/2 if np.isfinite(high) else max(2*low,energy[j])
        ms,mc,ks,kc,Pr=coefficients(probe,N,previous,bg,fraction,s);A=Q+np.diag(M*ms-ratio*N*ks-gamma);b=M*mc+data['eke_rate'].astype(L)-ratio*N*kc
        if np.any(A@energy+b>0):raise ValueError('monotone decreasing branch not certified')
        remaining=total-elapsed;end,integral=propagate(A,b,energy,remaining);pending=[(j,bounds[j][indices[j]-1]) for j in range(n) if indices[j]>0]
        def gap(point):return min((point[j]-threshold)/threshold for j,threshold in pending)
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
        if np.any(end<0):raise ValueError('negative physicalenergy')
        event=np.zeros(n,dtype=L);old_indices=indices.copy()
        if crossing:
            for j in range(n):
                while indices[j]>0 and end[j]<=bounds[j][indices[j]-1]*(1+128*np.finfo(L).eps):event[j]=bounds[j][indices[j]-1];indices[j]-=1
            if np.sum(indices)>=np.sum(old_indices):raise ValueError('historyevent transition unresolved')
        segments.append(dict(dt=duration,probe=probe,Pr=Pr,event=event));means[0]+=integral;means[1]+=ms*integral+mc*duration;means[2]+=ks*integral+kc*duration;means[3]+=gamma*integral;elapsed+=duration;energy=end;times.append(elapsed);path.append(energy.copy())
        if not crossing:break
    else:raise ValueError('historyeventsegmentcap')
    if not np.all(np.sqrt(2*energy/N)>s['mxl_min']):raise ValueError('minimumlength segment active')
    result={k:v for k,v in z.items() if k in ('N','N1','M','Q','source0','th','tl','sh','sl','uh','ul','vh','vl')};result.update(end=energy,mean=means[0]/total,mean_mu=means[1]/total,mean_kh=means[2]/total,heat=means[3]/total,fraction=float(fraction),stage_minimum=float(np.min(path)),times=np.array(times),energy_path=np.array(path),deltaT=z['dt'],deltaS=z['ds'],deltaU=z['du'],deltaV=z['dv'],Nnew=z['N1'],segment_dt=np.array([x['dt'] for x in segments]),segment_probe=np.array([x['probe'] for x in segments]),segment_Pr=np.array([x['Pr'] for x in segments]),segment_event_threshold=np.array([x['event'] for x in segments]),segment_count=len(segments),initial_energy=initial,monotonicity_certified=True,rhs_calls=0)
    return result
