"""Native common-pressure stratification with carried low-part corrections."""
import jax
import jax.numpy as jnp
from veros.core.density.gsw import gsw_rho


def stability(old_high, old_low, new_high, new_low, pressure, d, gravity, rho0):
    """Evaluate density pairs at a common pressure, retaining low-part effects."""
    def density(high, low, indices):
        S, T = high[1, indices], high[0, indices]
        s, t = low[1, indices], low[0, indices]
        return jax.jvp(lambda S,T:gsw_rho(S,T,pressure[:-1]),(S,T),(s,t))
    results=[];rounded=[]
    for high,low in ((old_high,old_low),(new_high,new_low)):
        upper,upper_low=density(high,low,slice(None,-1))
        lower,lower_low=density(high,low,slice(1,None))
        raw=-gravity/rho0*(lower-upper)/d[:-1]
        paired=raw-gravity/rho0*(lower_low-upper_low)/d[:-1]
        results.append(jnp.concatenate((paired,paired[-1:])))
        rounded.append(jnp.concatenate((raw,raw[-1:])))
    return dict(Nold=results[0],Nnew=results[1],Nmid=(results[0]+results[1])/2,rounded_Nmid=(rounded[0]+rounded[1])/2)
