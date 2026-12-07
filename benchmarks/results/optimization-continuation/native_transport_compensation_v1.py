"""Accurate weighted transport and roundoff compensation for a velocity column."""
import jax
import jax.numpy as jnp
barrier=jax.lax.optimization_barrier

def two_sum(a,b):
 total=barrier(a+b);back=barrier(total-a);apart=barrier(total-back);return total,barrier(barrier(a-apart)+barrier(b-back))

def two_product(a,b):
 product=barrier(a*b);split=jnp.asarray(134217729.,dtype=a.dtype);ca=barrier(split*a);cb=barrier(split*b);ah=barrier(ca-barrier(ca-a));bh=barrier(cb-barrier(cb-b));al=barrier(a-ah);bl=barrier(b-bh);error=barrier(barrier(barrier(barrier(ah*bh)-product)+barrier(ah*bl))+barrier(al*bh));return product,barrier(error+barrier(al*bl))

def weighted_sum(value,weight):
 high=jnp.zeros_like(value[...,0]);low=jnp.zeros_like(high)
 for index in range(value.shape[-1]):
  product,error=two_product(value[...,index],jnp.broadcast_to(weight[index],high.shape));high,increment=two_sum(high,product);high,low=two_sum(high,barrier(low+barrier(increment+error)))
 return high,low

def compensate(value,weight,target):
 index=jnp.argmin(jnp.abs(value),axis=-1);selected=jnp.take_along_axis(value,index[...,None],axis=-1)[...,0];thickness=jnp.take(weight,index)
 for _ in range(2):
  high,low=weighted_sum(value,weight);difference=barrier(barrier(target-high)-low);updated=selected+difference/thickness;value=jnp.where(jax.nn.one_hot(index,value.shape[-1],dtype=jnp.bool_),updated[...,None],value);selected=updated
 return value
