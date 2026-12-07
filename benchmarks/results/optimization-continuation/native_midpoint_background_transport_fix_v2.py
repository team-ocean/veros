"""Research pressure update preserving its actually consumed column transport."""
import importlib,hashlib
from pathlib import Path
from native_midpoint_background_pressure_capture_v1 import install as install_base
from native_transport_compensation_v1 import compensate

def install():
 metadata=install_base();module=importlib.import_module('veros.core.external.solve_pressure');original=module.barotropic_velocity_update
 from veros import veros_kernel,KernelOutput
 from veros.core.operators import numpy as npx,update,at
 @veros_kernel
 def conservative_barotropic_velocity_update(state):
  vs,s=state.variables,state.settings;assert s.nx==64 and s.ny==2 and s.nz==4 and not s.enable_partial_cells
  psi=vs.psi[...,vs.taup1];uloc=vs.research_pressure_uloc;vloc=vs.research_pressure_vloc
  gradient_u=(psi[3:-1,2:-2]-psi[2:-2,2:-2])/(vs.dxu[2:-2,None]*vs.cost[None,2:-2]);gradient_v=(psi[2:-2,3:-1]-psi[2:-2,2:-2])/vs.dyu[None,2:-2];depth_u=npx.sum(vs.maskU[2:-2,2:-2]*vs.dzt,axis=-1);depth_v=npx.sum(vs.maskV[2:-2,2:-2]*vs.dzt,axis=-1)
  target_u=s.dt_mom*uloc[2:-2,2:-2]-s.dt_mom*depth_u*gradient_u;target_v=s.dt_mom*vloc[2:-2,2:-2]-s.dt_mom*depth_v*gradient_v
  result=original(state);u=compensate(result.u[2:-2,2:-2,:,vs.taup1],vs.dzt,target_u);v=compensate(result.v[2:-2,2:-2,:,vs.taup1],vs.dzt,target_v)
  return KernelOutput(u=update(result.u,at[2:-2,2:-2,:,vs.taup1],u),v=update(result.v,at[2:-2,2:-2,:,vs.taup1],v),ssh=result.ssh)
 module.barotropic_velocity_update=conservative_barotropic_velocity_update;metadata['transport_compensation']=dict(path=__file__,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());metadata['transport_compensation_scope']='Roundoff-only reconciliation of vertically integrated provisional transport used by the unchanged pressure equation with stored corrected velocities. Smallest-magnitude layer carries the representational residual; original pressure/CN/source/energy equations and all criteria retained. Restricted64x2x4fullcellresearchcaller; fullstateAD not verified.';return metadata
