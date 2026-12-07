"""Evaluate the flat-bottom occupied transport projection before rounding faces."""
import numpy as np


def project(data):
    ld=np.longdouble
    u=data['u'].astype(ld);h=data['h'].astype(ld);width=data['width'].astype(ld)
    uw=np.zeros_like(u)
    uw[:,:-1]=(.5*u[:,1:]*h[1:]+.5*u[:,:-1]*h[:-1])/width[:-1]
    uw[:,0]+=.5*u[:,0]*h[0]/width[0]
    uw[:,-1]=.5*u[:,-1]*h[-1]/width[-1]
    ww=np.cumsum(-width*(uw-np.roll(uw,1,axis=0))/ld(data['dx']),axis=-1)
    nx=data['nx'];q=np.zeros((4*nx,4*nx),dtype=ld);center=np.zeros_like(q);volume=data['volume'].astype(ld).ravel()
    def transfer(left,right,flux):
        donor,receiver=(left,right) if flux>=0 else (right,left)
        q[donor,donor]-=abs(flux)/volume[donor];q[receiver,donor]+=abs(flux)/volume[receiver]
        for column in (left,right):
            center[left,column]-=flux/(2*volume[left]);center[right,column]+=flux/(2*volume[right])
    for i in range(nx):
        for level in range(4):
            transfer(4*i+level,4*((i+1)%nx)+level,uw[i,level]*ld(data['cross'])*width[level])
        for level in range(3):
            transfer(4*i+level,4*i+level+1,ww[i,level]*ld(data['dx'])*ld(data['cross']))
    return dict(data,uw=uw,ww=ww,up=np.asarray(q,float),center=np.asarray(center,float))
