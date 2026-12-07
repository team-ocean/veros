"""Research capped conditional map with native mean-coefficient feedback."""
import jax.numpy as jnp
from native_capped_conditional_moments_v2 import integrate

def cn(old,k,h,d,dt,forcing=None):
 matrix=jnp.broadcast_to(jnp.eye(4,dtype=old.dtype),old.shape+(4,))
 for i in range(3):
  c=.5*dt*k[...,i]/d[i];matrix=matrix.at[...,i,i].add(c/h[i]).at[...,i,i+1].add(-c/h[i]).at[...,i+1,i+1].add(c/h[i+1]).at[...,i+1,i].add(-c/h[i+1])
 rhs=2*old-jnp.einsum('...ij,...j->...i',matrix,old)
 if forcing is not None:rhs=rhs.at[...,-1].add(dt*forcing/h[-1])
 return jnp.linalg.solve(matrix,rhs[...,None])[...,0]

def conditional(k,control,e):
 h=e['h'];d=e['d'];dt=e['dt_seconds'];width=e['width'];pre_t=e['pre_temp']+control*e['pre_temp_direction'];pre_s=e['pre_salt']+control*e['pre_salt_direction'];incoming=e['incoming_u']+control*e['u_direction'];extra=jnp.array([2e-5,2e-5,2e-5,0.],dtype=k.dtype)
 temp=cn(pre_t,k+extra,h,d,dt,e['forcing_temp']);reference=pre_s[:,:1];salt=cn(pre_s-reference,k+extra,h,d,dt,e['forcing_salt'])+reference
 def stratification(t,s):
  n=e['grav']*(1.67e-4*jnp.diff(t,axis=-1)-.78e-3*jnp.diff(s,axis=-1))/d[:3];return jnp.concatenate((n,n[:,-1:]),axis=-1)
 nmid=(stratification(pre_t,pre_s)+stratification(temp,salt))/2;face=(k+jnp.roll(k,-1,axis=0))/2;u=cn(incoming,face,h,d,dt);gradient=jnp.diff((u+incoming)/2,axis=-1)/d[:3];stress=jnp.concatenate((face[:,:3]*gradient**2,jnp.zeros((k.shape[0],1),dtype=k.dtype)),axis=-1);production=(stress+jnp.roll(stress,1,axis=0))/2
 transport=e['transport']+control*e['transport_direction'];left=4*jnp.arange(k.shape[0])[:,None]+jnp.arange(3)[None,:];right=left+1;coefficient=e['alpha_tke']*(k[:,:3]+k[:,1:])/2/h[1:];transport=transport.at[left,left].add(-coefficient/width[:3]).at[left,right].add(coefficient/width[:3]).at[right,right].add(-coefficient/width[1:]).at[right,left].add(coefficient/width[1:])
 moments=integrate(e['energy'],production,transport,nmid,e['limits'],e['parameters'],dt,max_trials=512)
 return dict(**moments,temp=temp,salt=salt,u=u,nmid=nmid,production=production,stress=stress,transport=transport)
