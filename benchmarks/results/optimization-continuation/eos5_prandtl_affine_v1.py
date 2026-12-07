"""Exact affine branches of the native lagged-source Prandtl/floor rule."""
import numpy as np
L=np.longdouble
def coefficients(E,N,previous,bg,fraction,s):
    E,N,previous,bg=(np.asarray(v,dtype=L) for v in (E,N,previous,bg));a=L(s['c_k'])*np.sqrt(2/N);raw=a*E;Ri=N/np.maximum(previous/np.maximum(L(1e-12),raw),L(1e-12));Pr=np.maximum(1,np.minimum(10,L(6.6)*Ri));middle=(Pr>1)&(Pr<10)&(raw>L(1e-12))&(previous/np.maximum(L(1e-12),raw)>L(1e-12));turb_slope=np.where(middle,0,a/Pr);turb_const=np.where(middle,previous/(L(6.6)*N),0);turb=turb_slope*E+turb_const;below=turb<bg;kh_slope=np.where(below,(1-L(fraction))*turb_slope,turb_slope);kh_const=np.where(below,L(fraction)*bg+(1-L(fraction))*turb_const,turb_const);kh_slope[-1]=kh_const[-1]=0;mu_active=raw>L(s['kappaM_min']);return np.where(mu_active,a,0),np.where(mu_active,0,L(s['kappaM_min'])),kh_slope,kh_const,Pr
def thresholds(N,previous,bg,s):
    N,previous,bg=(np.asarray(v,dtype=L) for v in (N,previous,bg));a=L(s['c_k'])*np.sqrt(2/N);out=[]
    for j in range(len(N)):
        values=[L(s['kappaM_min'])/a[j]]
        pmin=max(L(1),min(L(10),L(6.6)*N[j]*L(1e-12)/previous[j])) if previous[j]>0 else L(10)
        if pmin<10:
            middle=previous[j]/(L(6.6)*N[j]);values.extend((pmin*middle/a[j],10*middle/a[j]));heat_cross=(pmin if bg[j]<=middle else L(10))*bg[j]/a[j]
        else:heat_cross=10*bg[j]/a[j]
        if j<len(N)-1:values.append(heat_cross)
        out.append(np.unique(np.array([v for v in values if v>0],dtype=L)))
    return out
