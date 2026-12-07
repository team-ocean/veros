"""Independent NumPy reference for staged symmetric tracer transport."""
import numpy as np
from capped_saved_state_reference_v1 import from_snapshot as original_snapshot, conditional
from quadratic_thermodynamics_v1 import density as quadratic_density,enthalpy as quadratic_enthalpy,THETA0


def advection(a,field):
    tau=int(a['tau']);u,v,w=(a[n][...,tau] for n in ('u','v','w'))
    r=(slice(2,-2),slice(2,-2));shape=a['maskT'][r].shape
    fx=.5*(field[1:-2,2:-2]+field[2:-1,2:-2])*u[1:-2,2:-2]*a['maskU'][1:-2,2:-2]
    fy=.5*(field[2:-2,1:-2]+field[2:-2,2:-1])*v[2:-2,1:-2]*a['maskV'][2:-2,1:-2]*a['cosu'][None,1:-2,None]
    fz=np.zeros(shape,dtype=np.result_type(field,u,v,w));fz[...,:-1]=.5*(field[2:-2,2:-2,:-1]+field[2:-2,2:-2,1:])*w[2:-2,2:-2,:-1]*a['maskW'][2:-2,2:-2,:-1]
    result=np.zeros_like(field)
    result[r]=-(fx[1:]-fx[:-1])/(a['cost'][None,2:-2,None]*a['dxt'][2:-2,None,None])-(fy[:,1:]-fy[:,:-1])/(a['cost'][None,2:-2,None]*a['dyt'][None,2:-2,None])-np.concatenate((fz[...,:1],np.diff(fz,axis=-1)),axis=-1)/a['dzt']
    return result


def boundaries(field):
    field=field.copy();field[:2]=field[-4:-2];field[-2:]=field[2:4]
    return field


def half(a,s,temp,salt):
    interval=.5*s['dt_tracer']
    middle={};end={}
    for name,field in [('temp',temp),('salt',salt)]:
        middle[name]=boundaries(field+.5*interval*advection(a,field))
        end[name]=boundaries(field+interval*advection(a,middle[name]))
    return end,middle


def from_snapshot(a,s):
    data=original_snapshot(a,s);tau=int(a['tau']);r=(slice(2,-2),slice(2,-2))
    pre,_=half(a,s,a['temp'][...,tau],a['salt'][...,tau])
    data['pre']={n:pre[n][r].reshape(-1,4) for n in ('temp','salt')}
    n=s['grav']*(1.67e-4*np.diff(data['pre']['temp'],axis=-1)-.78e-3*np.diff(data['pre']['salt'],axis=-1))/a['dzw'][:-1]
    data['npre']=np.concatenate((n,n[:,-1:]),axis=-1)
    return data


def transport_diagnostics(a,s,temp,salt):
    end,middle=half(a,s,temp,salt);mt,ms=middle['temp'],middle['salt'];g,rho=s['grav'],s['rho_0'];zt=-abs(a['zt'])
    hd=quadratic_enthalpy(mt,ms,zt,s)*a['maskT']
    dHd=advection(a,hd)
    dt,ds=advection(a,mt),advection(a,ms)
    diss=g*zt*((-1.67e-4-1e-5*(mt-THETA0))*dt+.78e-3*ds)-dHd
    density=quadratic_density(mt,ms,s)*a['maskT']
    vertical=.25*g/rho*a['w'][...,:-1,int(a['tau'])]*(density[...,:-1]+density[...,1:])*a['dzw'][:-1]
    diss[...,:-1]-=vertical/a['dzt'][:-1];diss[...,1:]-=vertical/a['dzt'][1:]
    mapped=np.zeros_like(diss)
    mapped[...,0]=diss[...,0]+.5*diss[...,1]
    mapped[...,1:-1]=.5*(diss[...,1:-1]+diss[...,2:])
    mapped[...,-1]=diss[...,-1]
    width=a['dzw'].copy();width[-1]/=2;r=(slice(2,-2),slice(2,-2))
    amount=np.sum(a['area_t'][r][...,None]*mapped[r]*width*a['maskW'][r])
    support=(a['tke'][...,int(a['tau'])]>0);support[...,-1]=a['maskW'][...,-1]
    measure=np.sum(a['area_t'][r][...,None]*width*support[r]*a['maskW'][r])
    return end,dHd,np.where(support,amount/measure,0)*a['maskW']
