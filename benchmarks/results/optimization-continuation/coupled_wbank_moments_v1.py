"""Exact frozen native-W transport/source/loss endpoint and mean energy."""


def coupled_energy(energy,production,loss,kappa,h,d,alpha,dt):
    import jax
    import jax.numpy as jnp
    from jax.scipy.linalg import expm

    width = d.at[-1].multiply(.5)
    q = jnp.zeros(energy.shape+(4,),dtype=energy.dtype)
    conductance = alpha*.5*(kappa[...,:-1]+kappa[...,1:])/h[1:]
    for i in range(3):
        c = conductance[...,i]
        q = q.at[...,i,i].add(-c/width[i])
        q = q.at[...,i,i+1].add(c/width[i])
        q = q.at[...,i+1,i].add(c/width[i+1])
        q = q.at[...,i+1,i+1].add(-c/width[i+1])
    generator = jnp.zeros(energy.shape[:-1]+(9,9),dtype=energy.dtype)
    generator = generator.at[...,:4,:4].set(dt*(q-loss[...,None]*jnp.eye(4)))
    generator = generator.at[...,:4,8].set(dt*production)
    generator = generator.at[...,4:8,:4].set(jnp.eye(4))
    propagator = jax.vmap(expm)(generator.reshape((-1,9,9))).reshape(generator.shape)
    initial = jnp.concatenate((energy,jnp.zeros_like(energy),jnp.ones(energy.shape[:-1]+(1,),dtype=energy.dtype)),axis=-1)
    output = jnp.einsum('...ij,...j->...i',propagator,initial)
    return output[...,:4],output[...,4:8]
