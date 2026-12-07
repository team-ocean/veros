"""Candidate pair maps and reverse derivatives retaining forward moments."""
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.prepared_column_native import prepare
from benchmarks.ad_demos.prepared_column_startup import integrate_empty
from eos5_jax_physical_floor_history_v1 import physical_floor_history
from eos5_jax_event_reverse_v1 import propagate_fixed
KEYS=('end','mean','mean_mu','mean_kh','heat')

def kernel(mode,args,weights):
    return integrate_empty(*args,weights) if mode==1 else physical_floor_history(*args)

def smooth_values(mode,args,weights):
    N,Q,M,bg,fraction,ratio,energy,previous,h,eke_rate,total,ck,ce,mxl_min,mu_floor,mu_max=args
    a=ck*jnp.sqrt(2/N);gamma=ce*jnp.sqrt(N/2)
    if mode==1:
        slope=((1-fraction)*a/10).at[-1].set(0)
    else:
        Pr=jnp.clip(6.6*N/jnp.maximum(previous/mu_floor,1e-12),1,10)
        slope=((1-fraction)*(a/Pr)).at[-1].set(0)
    constant=(fraction*bg).at[-1].set(0)
    A=Q+jnp.diag(-ratio*N*slope-gamma)
    forcing=M*mu_floor+eke_rate-ratio*N*constant
    end,integral=propagate_fixed(A,forcing,energy,total)
    mean=integral/total
    thermal=constant+slope*mean if mode==1 else (slope*integral+constant*total)/total
    heat=gamma*mean if mode==1 else gamma*integral/total
    return end,mean,jnp.full_like(N,mu_floor),thermal,heat

def reverse_values(mode):
    def capture(args,weights):
        event=kernel(mode,args,weights)
        values=tuple(jnp.where(event['status']==0,event[k],jnp.nan) for k in KEYS)
        return values,(args,weights,event['status'])
    @jax.custom_vjp
    def values(args,weights):return capture(args,weights)[0]
    def backward(residual,cotangent):
        args,weights,status=residual
        _,pullback=jax.vjp(lambda a,w:smooth_values(mode,a,w),args,weights)
        gradients=pullback(cotangent)
        return jax.tree.map(lambda x:jnp.where(status==0,x,jnp.nan),gradients)
    values.defvjp(capture,backward)
    return values
empty_reverse=reverse_values(1)
floor_reverse=reverse_values(2)

def quantities(mode,q,args,weights,reverse=False):
    values=list(args)
    values[3]=jnp.concatenate((args[3][:-1]*jnp.exp(q),jnp.zeros(1,dtype=q.dtype)))
    cn,z,event_args=prepare(*values)
    if reverse:
        moment=(empty_reverse if mode==1 else floor_reverse)(event_args,weights)
        event=dict(zip(KEYS,moment))
        aux={}
    else:
        event=kernel(mode,event_args,weights);aux=event
    out={k:event[k] for k in KEYS};out.update({k:z[k] for k in ('N','Nold','Nnew','M','Q','fraction','source0')})
    out.update(residual=jnp.log(event['mean_kh'][:-1]/values[3][:-1]),work=jnp.vdot(weights,z['N']*event['mean_kh']),cn_delta=cn['delta'],cn_high=cn['high'],cn_low=cn['low'],input_mu=values[2],input_kh=values[3],source_history=z['M']*event['mean_mu'])
    return out,aux
