"""Experimental positive-energy moments with physical floor-history normalization."""
import jax.numpy as jnp
from benchmarks.ad_demos.prepared_column_events import _propagate

def physical_floor_history(N,Q,M,bg,fraction,ratio,energy,previous,h,eke_rate,total,ck,ce,mxl_min,mu_floor,mu_max):
    eps=jnp.finfo(N.dtype).eps;n=N.shape[0];physical_viscosity=jnp.full_like(N,mu_floor)
    Ri=N/jnp.maximum(previous/physical_viscosity,1e-12)
    Pr=jnp.clip(6.6*Ri,1,10)
    a=ck*jnp.sqrt(2/N);gamma=ce*jnp.sqrt(N/2)
    slope=((1-fraction)*(a/Pr)).at[-1].set(0);constant=(fraction*bg).at[-1].set(0)
    A=Q+jnp.diag(-ratio*N*slope-gamma);forcing=M*mu_floor+eke_rate-ratio*N*constant
    equilibrium=-jnp.linalg.solve(A,forcing)
    lower_scale=jnp.minimum(1,jnp.min(energy/equilibrium));upper_scale=jnp.maximum(1,jnp.max(energy/equilibrium))
    padding=4096*eps*jnp.maximum(jnp.max(abs(equilibrium)),jnp.max(abs(energy)))
    lower=lower_scale*equilibrium-padding;upper=upper_scale*equilibrium+padding
    end,integral,ok=_propagate(A,forcing,energy,total)
    mean=integral/total;mean_mu=jnp.full_like(N,mu_floor);mean_kh=(slope*integral+constant*total)/total;heat=gamma*integral/total
    flow=total*(Q@mean);source=total*(M*mu_floor+eke_rate);work=total*ratio*N*mean_kh;diss=total*heat
    bank=end-energy-flow-source+work+diss;bank_bound=500*eps*jnp.max(energy+source+jnp.maximum(flow,0))
    domain=jnp.all(energy>0)&jnp.all(previous>=0)&jnp.all(N>1e-12)&jnp.all(M>=0)&jnp.all(eke_rate>=0)&jnp.all(bg>=0)&(bg[-1]==0)&jnp.all(h>0)&(fraction>=0)&(fraction<=1)&(total>0)&(ratio>0)&(ck>0)&(ce>0)&(mxl_min>0)&(mu_floor>0)&(mu_max>mu_floor)&jnp.all(forcing>=0)&jnp.all(A-jnp.diag(jnp.diag(A))>=0)&jnp.all(jnp.sum(A,axis=1)<0)&jnp.all(equilibrium>0)&jnp.all(lower>N*mxl_min**2/2)&jnp.all(upper<N*jnp.min(h)**2/2)&jnp.all(a*upper<mu_floor)&jnp.all(a[:-1]*upper[:-1]/Pr[:-1]<bg[:-1])
    accepted=domain&ok&jnp.all(end>0)&jnp.all(abs(bank)<=bank_bound)
    return dict(end=end,mean=mean,mean_mu=mean_mu,mean_kh=mean_kh,heat=heat,Pr=Pr,Ri=Ri,lower_energy=lower,upper_energy=upper,status=jnp.where(accepted,0,1),floor_domain_certified=accepted,bank_bound=bank_bound)
