"""Evaluate the same regional profiles in fixed affine coordinates."""

def observe(ocean,carry,reference_physical):
 import jax.numpy as jnp
 vs=carry.variables;volume=ocean.volume(carry);profiles=[];index=0
 for region in (ocean.north,ocean.south):
  weights=volume*region[...,None];denominator=jnp.maximum(jnp.sum(weights,axis=(0,1)),1)
  for name in ('temp','salt'):
   anomaly=getattr(vs,name)[2:-2,2:-2,:,vs.tau]-reference_physical[index]
   profiles.append(jnp.sum(anomaly*weights,axis=(0,1))/denominator);index+=1
 normalized=jnp.concatenate(profiles)/ocean.observation_scales[:60]
 return jnp.concatenate((normalized,ocean.observe(carry)[60:]))
