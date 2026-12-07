"""Independent quadratic-EOS stratification and centered mixing-energy identities."""
import numpy as np
from symmetric_saved_reference_v2 import from_snapshot as linear_snapshot
THETA0=283.0-273.15
def density(temp,salt,s):
 assert s['eq_of_state_type'] in (1,2)
 quadratic=5e-6 if s['eq_of_state_type']==2 else 0.
 anomaly=temp-THETA0
 return -s['rho_0']*(1.67e-4*anomaly+quadratic*anomaly**2-.78e-3*(salt-35.))
def stratification(temp,salt,d,s):
 return -s['grav']/s['rho_0']*np.diff(density(temp,salt,s),axis=-1)/d[:-1]
def from_snapshot(a,s):
 data=linear_snapshot(a,s);n=stratification(data['pre']['temp'],data['pre']['salt'],a['dzw'],s);data['npre']=np.concatenate((n,n[:,-1:]),axis=-1);return data
def enthalpy(temp,salt,z,s):
 quadratic=5e-6 if s['eq_of_state_type']==2 else 0.;anomaly=temp-THETA0
 return s['grav']*z*(-1.67e-4*anomaly-quadratic*anomaly**2+.78e-3*(salt-35.))
def mixing_energy(data,s,k,v,z):
 L=np.longdouble;dt=L(s['dt_mom']);rho=L(s['rho_0']);g=L(s['grav']);area=L(data['dx'])*L(data['cross']);h=data['h'].astype(L);width=data['width'].astype(L);z=z.astype(L);oldT=data['pre']['temp'].astype(L);oldS=data['pre']['salt'].astype(L);newT=v['temp'].astype(L);newS=v['salt'].astype(L);q=L(5e-6 if s['eq_of_state_type']==2 else 0.);reference=L(THETA0)
 delta=g*z*(-L(1.67e-4)*(newT-oldT)-q*(newT-oldT)*(newT+oldT-2*reference)+L(.78e-3)*(newS-oldS));pe_by_column=rho*area*np.sum(delta*h,axis=-1)
 midT=(newT+oldT)/2;midS=(newS+oldS)/2;AT=g*z*(-L(1.67e-4)-2*q*(midT-reference));AS=np.broadcast_to(g*z*L(.78e-3),AT.shape);coefficient=k.astype(L)+v['background'].astype(L);fluxT=coefficient[:,:-1]*np.diff(midT,axis=-1)/data['d'][:-1].astype(L);fluxS=coefficient[:,:-1]*np.diff(midS,axis=-1)/data['d'][:-1].astype(L);enthalpy_rate=np.zeros_like(coefficient);enthalpy_rate[:,:-1]=(fluxT*(AT[:,:-1]-AT[:,1:])+fluxS*(AS[:,:-1]-AS[:,1:]))/width[:-1];buoyancy=coefficient*v['nmid'].astype(L);buoyancy[:,-1]=0;conversion=enthalpy_rate-buoyancy;conversion_by_column=rho*dt*area*np.sum(conversion*width,axis=-1);flux_by_column=rho*dt*area*np.sum(enthalpy_rate*width,axis=-1)
 return dict(pe_by_column=pe_by_column,conversion_by_column=conversion_by_column,conversion_rate=conversion,flux_by_column=flux_by_column)
