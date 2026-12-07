"""Bounded capped moments with shear production linear in instantaneous viscosity."""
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
        change=(transport@current.reshape(count)).reshape(shape)+(production@viscosity.reshape(count)).reshape(shape)-viscosity*work_n-heat
        return jnp.concatenate((change.reshape(count),current.reshape(count),viscosity.reshape(count),heat.reshape(count)))
    initial=jnp.concatenate((energy.reshape(count),jnp.zeros(3*count,dtype=dtype)));initial_rhs=rhs(initial)
    # time,state,derivative,nextstep,accepted,rejected,lastrejected,status,minstage,maxerror
    carry=(jnp.asarray(0.,dtype),initial,initial_rhs,maximum_step,jnp.int32(0),jnp.int32(0),jnp.bool_(False),jnp.int32(0),jnp.min(energy),jnp.asarray(0.,dtype))
    def attempt(values):
        time,y,f,next_step,accepted,rejected,last_rejected,status,minimum,max_error=values
        guard_time=jax.lax.stop_gradient(time);minimum_step=10*jnp.abs(jnp.nextafter(guard_time,jnp.asarray(jnp.inf,dtype))-guard_time)
        step=jnp.minimum(jnp.minimum(next_step,maximum_step),dt-time);new_time=jnp.minimum(time+step,dt);step=new_time-time
        stages=jnp.zeros((13,y.size),dtype=dtype).at[0].set(f)
        def stage(index,inside):
            derivatives,local_min=inside;increment=step*jnp.sum(a[index,:,None]*derivatives[:12],axis=0);candidate=y+increment;derivatives=derivatives.at[index].set(rhs(candidate));return derivatives,jnp.minimum(local_min,jnp.min(candidate[:count]))
        stages,stage_min=jax.lax.fori_loop(1,12,stage,(stages,jnp.min(y[:count])))
        candidate=y+step*jnp.sum(b[:,None]*stages[:12],axis=0);candidate_rhs=rhs(candidate);stages=stages.at[12].set(candidate_rhs);stage_min=jnp.minimum(stage_min,jnp.min(candidate[:count]))
        scale=atol+jnp.maximum(jnp.abs(y),jnp.abs(candidate))*rtol;err5=jnp.sum(e5[:,None]*stages,axis=0)/scale;err3=jnp.sum(e3[:,None]*stages,axis=0)/scale;square5=jnp.sum(err5*err5);square3=jnp.sum(err3*err3);denominator=square5+.01*square3
        error=jnp.where(denominator>0,jnp.abs(step)*square5/safe_sqrt(jnp.where(denominator>0,denominator,1.)*y.size),0.)
        finite=jnp.all(jnp.isfinite(candidate))&jnp.all(jnp.isfinite(stages))&jnp.isfinite(error);positive=stage_min>=0;size_ok=(step>0)&(step>=minimum_step);valid=finite&positive&size_ok
        new_status=jnp.where(~size_ok,4,jnp.where(~positive,3,jnp.where(~finite,2,0))).astype(jnp.int32)
        accept=valid&(error<1.);safe_error=jnp.where(error>0,error,1.);base_factor=COEFFICIENTS['safety']*safe_error**(-1./8)
        accepted_factor=jnp.where(error==0,COEFFICIENTS['maximum_factor'],jnp.minimum(COEFFICIENTS['maximum_factor'],base_factor));accepted_factor=jnp.where(last_rejected,jnp.minimum(1.,accepted_factor),accepted_factor);rejected_factor=jnp.maximum(COEFFICIENTS['minimum_factor'],base_factor);factor=jnp.where(accept,accepted_factor,rejected_factor)
        updated=(jnp.where(accept,new_time,time),jnp.where(accept,candidate,y),jnp.where(accept,candidate_rhs,f),step*factor,accepted+accept.astype(jnp.int32),rejected+(~accept).astype(jnp.int32),~accept,new_status,jnp.minimum(minimum,stage_min),jnp.maximum(max_error,error))
        trace=jnp.array([time,step,error,accept.astype(dtype),stage_min,new_status.astype(dtype)],dtype=dtype)
        return updated,trace
    def scan(values,_):
        active=(values[0]<dt)&(values[7]==0)
        return jax.lax.cond(active,attempt,lambda current:(current,jnp.zeros(6,dtype=dtype)),values)
    final,trace=jax.lax.scan(jax.checkpoint(scan,prevent_cse=False),carry,xs=None,length=max_trials)
    time,y,_,_,accepted,rejected,_,status,minimum,max_error=final;status=jnp.where((status==0)&(time<dt),5,status)
    return dict(endpoint=y[:count].reshape(shape),mean_energy=y[count:2*count].reshape(shape)/dt,mean_viscosity=y[2*count:3*count].reshape(shape)/dt,mean_heat=y[3*count:].reshape(shape)/dt,time=time,status=status,accepted=accepted,rejected=rejected,trials=accepted+rejected,minimum_stage_energy=minimum,maximum_attempted_error_norm=max_error,trace=trace)
