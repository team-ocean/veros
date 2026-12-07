"""Joint conservative W-grid transport, source and loss energy moments."""

def transport_generator(state):
    import jax
    import jax.numpy as jnp
    from veros.core import advection,utilities
    vs=state.variables
    velocity=advection.calculate_velocity_on_wgrid_kernel(state)
    u,v,w=velocity.u_wgrid,velocity.v_wgrid,velocity.w_wgrid
    width=vs.dzw.at[-1].multiply(.5)

    def tendency(values):
        field=jnp.zeros_like(vs.kappaM).at[2:4,2:4].set(values.reshape(2,2,4))
        field=utilities.enforce_boundaries(field,True)
        east=.5*u[1:4,2:4]*(field[2:5,2:4]+field[1:4,2:4])-.5*jnp.abs(u[1:4,2:4])*(field[2:5,2:4]-field[1:4,2:4])*vs.maskW[2:5,2:4]*vs.maskW[1:4,2:4]
        north=.5*vs.cosu[None,1:4,None]*v[2:4,1:4]*(field[2:4,2:5]+field[2:4,1:4])-.5*jnp.abs(vs.cosu[None,1:4,None]*v[2:4,1:4])*(field[2:4,2:5]-field[2:4,1:4])*vs.maskW[2:4,2:5]*vs.maskW[2:4,1:4]
        top=jnp.zeros((2,2,4),dtype=field.dtype)
        top=top.at[...,:3].set(.5*w[2:4,2:4,:3]*(field[2:4,2:4,1:]+field[2:4,2:4,:3])-.5*jnp.abs(w[2:4,2:4,:3])*(field[2:4,2:4,1:]-field[2:4,2:4,:3])*vs.maskW[2:4,2:4,1:]*vs.maskW[2:4,2:4,:3])
        result=-(east[1:]-east[:-1])/(vs.cost[None,2:4,None]*vs.dxt[2:4,None,None])-(north[:,1:]-north[:,:-1])/(vs.cost[None,2:4,None]*vs.dyt[None,2:4,None])
        result=result-jnp.concatenate((top[...,:1],jnp.diff(top,axis=-1)),axis=-1)/width
        return result.reshape(16)

    return jax.vmap(tendency)(jnp.eye(16,dtype=vs.kappaM.dtype)).T


def coupled_energy(energy,production,loss,kappa,h,d,alpha,dt,advection):
    import jax.numpy as jnp
    from jax.scipy.linalg import expm
    from veros.core import utilities
    width=d.at[-1].multiply(.5)
    k=kappa[2:4,2:4].reshape(4,4)
    q=advection
    for column in range(4):
        for level in range(3):
            coefficient=alpha*.5*(k[column,level]+k[column,level+1])/h[level+1]
            left,right=4*column+level,4*column+level+1
            q=q.at[left,left].add(-coefficient/width[level])
            q=q.at[left,right].add(coefficient/width[level])
            q=q.at[right,left].add(coefficient/width[level+1])
            q=q.at[right,right].add(-coefficient/width[level+1])
    generator=jnp.zeros((33,33),dtype=energy.dtype)
    generator=generator.at[:16,:16].set(dt*(q-jnp.diag(loss[2:4,2:4].reshape(16))))
    generator=generator.at[:16,32].set(dt*production[2:4,2:4].reshape(16))
    generator=generator.at[16:32,:16].set(jnp.eye(16,dtype=energy.dtype))
    initial=jnp.concatenate((energy[2:4,2:4].reshape(16),jnp.zeros(16,dtype=energy.dtype),jnp.ones(1,dtype=energy.dtype)))
    values=expm(generator)@initial
    endpoint=jnp.zeros_like(energy).at[2:4,2:4].set(values[:16].reshape(2,2,4))
    mean=jnp.zeros_like(energy).at[2:4,2:4].set(values[16:32].reshape(2,2,4))
    return utilities.enforce_boundaries(endpoint,True),utilities.enforce_boundaries(mean,True)
