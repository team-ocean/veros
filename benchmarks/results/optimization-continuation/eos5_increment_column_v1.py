"""Research column increments and path-integrated thermodynamic conjugates."""
import numpy as np
L=np.longdouble
def increment(old,k,h,d,dt):
    old,k,h,d=(np.asarray(v,dtype=L) for v in (old,k,h,d));dt=L(dt);n=len(old);q=k[:-1]/d[:-1];lower=-dt/2*q/h[1:];upper=-dt/2*q/h[:-1];diag=np.ones(n,dtype=L);diag[:-1]-=upper;diag[1:]-=lower;flux=q*np.diff(old);rhs=np.zeros(n,dtype=L);rhs[:-1]+=dt*flux/h[:-1];rhs[1:]-=dt*flux/h[1:]
    for j in range(1,n):
        multiplier=lower[j-1]/diag[j-1];diag[j]-=multiplier*upper[j-1];rhs[j]-=multiplier*rhs[j-1]
    delta=np.empty(n,dtype=L);delta[-1]=rhs[-1]/diag[-1]
    for j in range(n-2,-1,-1):delta[j]=(rhs[j]-upper[j]*delta[j+1])/diag[j]
    high=np.asarray(old+delta,dtype=np.float64);low=np.asarray((old-high.astype(L))+delta,dtype=np.float64)
    return delta,high,low
def conjugates(oldT,oldS,deltaT,deltaS,pressure,eos,nodes):
    x,w=np.polynomial.legendre.leggauss(nodes);AT=np.zeros_like(deltaT,dtype=L);AS=AT.copy()
    for theta,weight in zip((x.astype(L)+1)/2,w.astype(L)/2):
        T=oldT.astype(L)+theta*deltaT;S=oldS.astype(L)+theta*deltaS;AT+=weight*eos['gsw_dHdT'](S,T,pressure.astype(L));AS+=weight*eos['gsw_dHdS'](S,T,pressure.astype(L))
    return AT,AS
