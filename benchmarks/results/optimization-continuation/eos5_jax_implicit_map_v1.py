"""Native mean-equation observations with incoming turbulent-energy control."""
import jax.numpy as jnp
from eos5_jax_conditional_v2 import prepare
from eos5_jax_event_v2 import event_moments


def quantities(q, log_energy, args, weights):
    n=args[2].shape[0]
    values=list(args)
    values[2]=args[2]*jnp.exp(q[:n])
    values[3]=jnp.concatenate((args[3][:-1]*jnp.exp(q[n:]),jnp.zeros(1,dtype=q.dtype)))
    values[9]=args[9]*jnp.exp(log_energy)
    cn,z,event_args=prepare(*values)
    event=event_moments(*event_args)
    residual=jnp.concatenate((jnp.log(event['mean_mu']/values[2]),jnp.log(event['mean_kh'][:-1]/values[3][:-1])))
    work=jnp.vdot(weights,z['N']*event['mean_kh'])
    out={k:event[k] for k in ('end','mean','mean_mu','mean_kh','heat')}
    out.update(residual=residual,work=work,cn_delta=cn['delta'],cn_high=cn['high'],cn_low=cn['low'])
    out.update({k:z[k] for k in ('N','Nold','Nnew','M','Q','fraction','source0')})
    trace={k:event[k] for k in ('segment_count','segment_dt','segment_event_threshold','segment_Pr','energy_path','times','status','continuous_branch_certified','stage_minimum')}
    return out,trace
