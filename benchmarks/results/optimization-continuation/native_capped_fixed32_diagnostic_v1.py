"""Diagnostic fixed32max-step branch of the same capped DOP853moment equations."""
from pathlib import Path
import json
import jax
import jax.numpy as jnp
from veros.core.operators import safe_sqrt
COEFFICIENTS=json.loads(Path(__file__).with_name('capped-dop853-coefficients-v1.json').read_text())

def integrate(energy,production,transport,nmid,limits,parameters,dt,*,max_trials=512):
    shape=energy.shape;count=energy.size;dtype=energy.dtype;ck,ce,floor,kmax,positive_policy=parameters
    work_n=nmid.at[...,-1].set(0.);gamma=ce*safe_sqrt(nmid/2)
    a=jnp.asarray(COEFFICIENTS['A'],dtype=dtype);b=jnp.asarray(COEFFICIENTS['B'],dtype=dtype);e3=jnp.asarray(COEFFICIENTS['E3'],dtype=dtype);e5=jnp.asarray(COEFFICIENTS['E5'],dtype=dtype)
    maximum_step=dt/32;rtol=jnp.asarray(1e-13,dtype);atol=jnp.asarray(1e-17,dtype)
    def rhs(y):
        current=y[:count].reshape(shape);root=safe_sqrt(current);length=jnp.maximum(floor,jnp.minimum(safe_sqrt(2*current/nmid),limits));viscosity=jnp.minimum(kmax,ck*length*root);damping=ce*root/length;damping=jnp.where(positive_policy>0.5,jnp.maximum(damping,gamma),damping);heat=damping*current
        change=(transport@current.reshape(count)).reshape(shape)+production-viscosity*work_n-heat
        return jnp.concatenate((change.reshape(count),current.reshape(count),viscosity.reshape(count),heat.reshape(count)))
    initial=jnp.concatenate((energy.reshape(count),jnp.zeros(3*count,dtype=dtype)));initial_rhs=rhs(initial)
    step=dt/32
    def advance(carry,index):
        y,f,minimum=carry;stages=jnp.zeros((13,y.size),dtype=dtype).at[0].set(f)
        def stage(position,inside):
            values,local_min=inside;candidate=y+step*jnp.sum(a[position,:,None]*values[:12],axis=0);return values.at[position].set(rhs(candidate)),jnp.minimum(local_min,jnp.min(candidate[:count]))
        stages,local_min=jax.lax.fori_loop(1,12,stage,(stages,jnp.min(y[:count])));candidate=y+step*jnp.sum(b[:,None]*stages[:12],axis=0);derivative=rhs(candidate);local_min=jnp.minimum(local_min,jnp.min(candidate[:count]));return (candidate,derivative,jnp.minimum(minimum,local_min)),jnp.array([index*step,step,0.,1.,local_min,0.],dtype=dtype)
    initial=jnp.concatenate((energy.reshape(count),jnp.zeros(3*count,dtype=dtype)));(y,_,minimum),trace=jax.lax.scan(advance,(initial,rhs(initial),jnp.min(energy)),jnp.arange(32));status=jnp.where(jnp.all(jnp.isfinite(y))&(minimum>=0),0,3)
    return dict(endpoint=y[:count].reshape(shape),mean_energy=y[count:2*count].reshape(shape)/dt,mean_viscosity=y[2*count:3*count].reshape(shape)/dt,mean_heat=y[3*count:].reshape(shape)/dt,time=dt,status=status,accepted=jnp.int32(32),rejected=jnp.int32(0),trials=jnp.int32(32),minimum_stage_energy=minimum,maximum_attempted_error_norm=jnp.asarray(0.,dtype),trace=trace)
