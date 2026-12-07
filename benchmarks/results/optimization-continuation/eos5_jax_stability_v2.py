"""Common-pressure density differences from native EOS derivatives along a path."""
import jax
import jax.numpy as jnp
import numpy as np
from veros.core.density.gsw import gsw_rho

NODES,WEIGHTS=np.polynomial.legendre.leggauss(8)
NODES=(NODES+1)/2
WEIGHTS=WEIGHTS/2


def stability(old_high,old_low,new_high,new_low,pressure,d,gravity,rho0):
    """Integrate the density differential along each carried vertical interval."""
    theta=jnp.asarray(NODES)[:,None]
    weights=jnp.asarray(WEIGHTS)[:,None]
    results=[]
    for high,low in ((old_high,old_low),(new_high,new_low)):
        delta=(high[:,1:]-high[:,:-1])+(low[:,1:]-low[:,:-1])
        T=high[0,:-1][None,:]+theta*delta[0][None,:]+low[0,:-1][None,:]
        S=high[1,:-1][None,:]+theta*delta[1][None,:]+low[1,:-1][None,:]
        tangent=(jnp.broadcast_to(delta[1],S.shape),jnp.broadcast_to(delta[0],T.shape))
        _,density_difference=jax.jvp(lambda S,T:gsw_rho(S,T,pressure[:-1][None,:]),(S,T),tangent)
        Nsqr=-gravity/rho0*jnp.sum(weights*density_difference,axis=0)/d[:-1]
        results.append(jnp.concatenate((Nsqr,Nsqr[-1:])))
    return dict(Nold=results[0],Nnew=results[1],Nmid=(results[0]+results[1])/2)
