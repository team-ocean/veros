"""Full wet-grid native upwind generator and capped integrated moments."""
import jax
import jax.numpy as jnp
from native_capped_conditional_moments_v4 import integrate

def transport_generator(state):
 from veros.core import advection,utilities
 vs=state.variables;nx=state.settings.nx;ny=state.settings.ny;nz=state.settings.nz;count=nx*ny*nz;velocity=advection.calculate_velocity_on_wgrid_kernel(state);u,v,w=velocity.u_wgrid,velocity.v_wgrid,velocity.w_wgrid;width=vs.dzw.at[-1].multiply(.5)
 def tendency(values):
  field=jnp.zeros_like(vs.kappaM).at[2:-2,2:-2].set(values.reshape(nx,ny,nz));field=utilities.enforce_boundaries(field,True)
  east=.5*u[1:-2,2:-2]*(field[2:-1,2:-2]+field[1:-2,2:-2])-.5*jnp.abs(u[1:-2,2:-2])*(field[2:-1,2:-2]-field[1:-2,2:-2])*vs.maskW[2:-1,2:-2]*vs.maskW[1:-2,2:-2]
  north=.5*vs.cosu[None,1:-2,None]*v[2:-2,1:-2]*(field[2:-2,2:-1]+field[2:-2,1:-2])-.5*jnp.abs(vs.cosu[None,1:-2,None]*v[2:-2,1:-2])*(field[2:-2,2:-1]-field[2:-2,1:-2])*vs.maskW[2:-2,2:-1]*vs.maskW[2:-2,1:-2]
  top=jnp.zeros((nx,ny,nz),dtype=field.dtype);top=top.at[...,:-1].set(.5*w[2:-2,2:-2,:-1]*(field[2:-2,2:-2,1:]+field[2:-2,2:-2,:-1])-.5*jnp.abs(w[2:-2,2:-2,:-1])*(field[2:-2,2:-2,1:]-field[2:-2,2:-2,:-1])*vs.maskW[2:-2,2:-2,1:]*vs.maskW[2:-2,2:-2,:-1])
  result=-(east[1:]-east[:-1])/(vs.cost[None,2:-2,None]*vs.dxt[2:-2,None,None])-(north[:,1:]-north[:,:-1])/(vs.cost[None,2:-2,None]*vs.dyt[None,2:-2,None]);result=result-jnp.concatenate((top[...,:1],jnp.diff(top,axis=-1)),axis=-1)/width
  return result.reshape(count)
 return jax.vmap(tendency)(jnp.eye(count,dtype=vs.kappaM.dtype)).T

def capped_energy(state,energy,production,nmid,kappa,advection,production_matrix):
 vs,s=state.variables,state.settings;r=(slice(2,-2),slice(2,-2));shape=energy[r].shape;count=energy[r].size;k=kappa[r].reshape(-1,s.nz);width=vs.dzw.at[-1].multiply(.5);left=s.nz*jnp.arange(k.shape[0])[:,None]+jnp.arange(s.nz-1)[None,:];right=left+1;coefficient=s.alpha_tke*(k[:,:-1]+k[:,1:])/2/vs.dzt[1:];q=advection.at[left,left].add(-coefficient/width[:-1]).at[left,right].add(coefficient/width[:-1]).at[right,right].add(-coefficient/width[1:]).at[right,left].add(coefficient/width[1:]);limits=jnp.minimum(-vs.zw+vs.dzw/2,vs.ht[r][...,None]+vs.zw);parameters=jnp.asarray([s.c_k,s.c_eps,s.mxl_min,s.kappaM_max,float(s.enable_tke_positive_diffusion)],dtype=k.dtype);moments=integrate(energy[r],production_matrix,q,nmid[r],limits,parameters,jnp.asarray(s.dt_mom,dtype=k.dtype),max_trials=512)
 return moments,q
