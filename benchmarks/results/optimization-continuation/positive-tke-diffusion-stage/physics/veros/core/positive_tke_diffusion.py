"""Experimental native solve for conservative diffusion of positive updated TKE."""

import jax
import jax.numpy as jnp
from veros import veros_kernel
from veros.core import utilities
from veros.core.operators import update,at


def _positive(active,arguments):
    a,b,c,d,water,edge,b_edge,rates=arguments
    return utilities.solve_implicit(
        jnp.where(active,a,0.),jnp.where(active,b+rates,1.),jnp.where(active,c,0.),
        jnp.where(active,d,0.),water,b_edge=jnp.where(active,b_edge+rates,1.),edge_mask=edge,
    )


def _raw(positive,arguments):
    a,b,c,d,water,edge,b_edge,rates=arguments
    diagonal=jnp.where(edge,b_edge,b)+rates
    result=d-(diagonal-1)*positive
    lower=jnp.where(edge,0.,a)
    result=update(result,at[...,1:],result[...,1:]-lower[...,1:]*positive[...,:-1])
    result=update(result,at[...,:-1],result[...,:-1]-c[...,:-1]*positive[...,1:])
    return jnp.where(water,result,0.)


@veros_kernel
def positive_diffusion_column(a,b,c,d,water,edge,b_edge,rates):
    arguments=(a,b,c,d,water,edge,b_edge,rates)
    frozen=jax.tree.map(jax.lax.stop_gradient,arguments)
    initial=(frozen[3]>0)&water

    def condition(state):
        iteration,active,changed=state
        return (iteration<d.shape[-1]+1)&changed

    def iteration(state):
        count,active,changed=state
        positive=_positive(active,frozen)
        raw=_raw(positive,frozen)
        updated=(active|(raw>0))&water
        return count+1,updated,jnp.any(updated!=active)

    _,active,changed=jax.lax.while_loop(condition,iteration,(0,initial,jnp.bool_(True)))
    positive=_positive(active,arguments)
    raw=jnp.where(active,positive,_raw(positive,arguments))
    correction=jnp.where(water[...,-1],jnp.maximum(-raw[...,-1],0.),0.)
    energy=update(raw,at[...,-1],jnp.maximum(raw[...,-1],0.))
    consistent=(~changed)&jnp.all(positive>=0)&jnp.all(active|(~water)|(_raw(positive,arguments)<=0))
    return jnp.where(consistent,energy,jnp.nan),jnp.where(consistent,correction,jnp.nan)
