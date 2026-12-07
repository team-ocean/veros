"""Full constitutive-law ODE check independent of event partitioning."""
import numpy as np
from scipy.integrate import solve_ivp

def integrate(host,out,method,max_rhs=6000):
    n=len(host['h']);N=out['N'];M=out['M'];Q=out['Q'];fraction=out['fraction'];duration=float(host['dt_mom']);ratio=float(host['dt_tracer'])/duration
    scales=np.stack((np.maximum(host['energy'],1e-20),np.maximum(host['energy'],1e-20),np.maximum(out['input_mu'],1e-20),np.maximum(out['input_kh'],1e-20),np.maximum(float(host['ce'])*np.sqrt(N/2)*host['energy'],1e-20)))
    initial=np.zeros((5,n));initial[0]=host['energy']/scales[0];calls=0;minimum=np.inf
    def rhs(t,y):
        nonlocal calls,minimum
        calls+=1;assert calls<=max_rhs,'full-lawRHSbudget';E=y.reshape(5,n)[0]*scales[0];minimum=min(minimum,float(np.min(E)));assert np.all(E>=0),'strictfull-lawstagepositivity'
        ell=np.maximum(float(host['mxl_min']),np.sqrt(2*E/N));assert np.max(ell)<np.min(host['h']),'full-lawfreegeometry'
        raw=float(host['ck'])*ell*np.sqrt(E);mu=np.clip(raw,float(host['mu_floor']),float(host['mu_max']));assert np.all(raw<float(host['mu_max'])),'full-lawinactivecap'
        Ri=N/np.maximum(host['previous']/np.maximum(float(host['mu_floor']),raw),1e-12);Pr=np.clip(6.6*Ri,1,10);thermal=raw/Pr;kh=np.where(thermal<host['bg'],fraction*host['bg']+(1-fraction)*thermal,thermal);kh[-1]=0;heat=float(host['ce'])*E**1.5/ell
        values=np.stack((duration*(Q@E+M*mu+host['eke_rate']-ratio*N*kh-heat),E,mu,kh,heat));return (values/scales).ravel()
    solution=solve_ivp(rhs,(0.,1.),initial.ravel(),method=method,rtol=2.3e-14,atol=2e-15)
    assert solution.success,solution.message
    last=solution.y[:,-1].reshape(5,n)*scales
    return dict(zip(('end','mean','mean_mu','mean_kh','heat'),last)),dict(method=method,nfev=solution.nfev,minimum_stage_energy=minimum)
