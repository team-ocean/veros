"""Coarse zero-start column observations under a log-circulation control."""
import jax.numpy as jnp
from benchmarks.ad_demos.prepared_column_native import prepare
from benchmarks.ad_demos.prepared_column_startup import integrate_empty

def circulation_quantities(q,alpha,args,weights):
    values=list(args)
    values[0]=args[0].at[2:].set(args[0][2:]*jnp.exp(alpha))
    values[1]=args[1].at[2:].set(args[1][2:]*jnp.exp(alpha))
    values[3]=jnp.concatenate((args[3][:-1]*jnp.exp(q),jnp.zeros(1,dtype=q.dtype)))
    cn,z,event_args=prepare(*values)
    event=integrate_empty(*event_args,weights)
    out={k:event[k] for k in ('end','mean','mean_mu','mean_kh','heat')}
    out.update({k:z[k] for k in ('N','Nold','Nnew','M','Q','fraction','source0')})
    out.update(residual=jnp.log(event['mean_kh'][:-1]/values[3][:-1]),work=jnp.vdot(weights,z['N']*event['mean_kh']),cn_delta=cn['delta'],cn_high=cn['high'],cn_low=cn['low'],input_mu=values[2],input_kh=values[3],old_high=values[0],old_low=values[1],source_history=z['M']*event['mean_mu'])
    return out,event
