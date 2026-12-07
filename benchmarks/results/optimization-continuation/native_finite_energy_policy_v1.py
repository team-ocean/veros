"""Research-only finite W-bank coupling to actual native tracer/friction kernels."""
from copy import copy
import hashlib
from pathlib import Path

def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())

_ORIGINAL_KERNEL_BINDINGS = None

def install(*, transport_diffusivity=0.,root_iterations=48,feasible_margin=1e-10):
 import jax
 import jax.numpy as jnp
 from veros import veros_kernel,veros_routine,KernelOutput
 from veros.variables import allocate
 from veros.core import thermodynamics,tke,numerics,density,utilities,geometry
 from veros.core.operators import update,at,numpy as npx
 global _ORIGINAL_KERNEL_BINDINGS
 if _ORIGINAL_KERNEL_BINDINGS is None:
  _ORIGINAL_KERNEL_BINDINGS=(thermodynamics.vertmix_tempsalt,tke.set_tke_diffusivities,tke.integrate_tke_kernel)
 original_mix,original_set,original_integrate=_ORIGINAL_KERNEL_BINDINGS
 assert root_iterations==48 and 0<feasible_margin<1e-8

 @veros_kernel
 def physical_shear(state):
  """Credit new-gradient viscous work; leave BE numerical damping as heat."""
  vs=state.variables;source=allocate(state.dimensions,('xt','yt','zt'))
  for grid,velocity in (('U',vs.u),('V',vs.v)):
   diss=allocate(state.dimensions,('xt','yt','zt'))
   if grid=='U':
    viscosity=.5*(vs.kappaM[1:-2,1:-2,:-1]+vs.kappaM[2:-1,1:-2,:-1]);mask=vs.maskU[1:-2,1:-2,1:]&vs.maskU[1:-2,1:-2,:-1]
   else:
    viscosity=.5*(vs.kappaM[1:-2,1:-2,:-1]+vs.kappaM[1:-2,2:-1,:-1]);mask=vs.maskV[1:-2,1:-2,1:]&vs.maskV[1:-2,1:-2,:-1]
   gradient=(velocity[1:-2,1:-2,1:,vs.taup1]-velocity[1:-2,1:-2,:-1,vs.taup1])/vs.dzw[:-1]
   diss=update(diss,at[1:-2,1:-2,:-1],viscosity*gradient**2*mask)
   source=source+(numerics.ugrid_to_tgrid(state,diss) if grid=='U' else numerics.vgrid_to_tgrid(state,diss))
  return source

 @veros_kernel
 def transport_banks(state):
  """BE solve on the actual native W horizontal divergence of a two-column tile."""
  vs=state.variables;settings=state.settings
  assert settings.nx==settings.ny==2 and settings.enable_cyclic_x and not settings.enable_partial_cells
  old=vs.tke[2:-2,2:-2,:,vs.tau]
  def operator(interior):
   full=update(vs.tke[...,vs.tau],at[2:-2,2:-2],interior);full=utilities.enforce_boundaries(full,True)
   east=allocate(state.dimensions,('xt','yt','zt'));north=npx.zeros_like(east)
   east=update(east,at[:-1],transport_diffusivity*(full[1:]-full[:-1])/vs.dxu[:-1,None,None]*vs.maskW[1:]*vs.maskW[:-1])
   return interior-settings.dt_mom*geometry.wgrid_horizontal_divergence(state,east,north)
  beta=2*settings.dt_mom*transport_diffusivity/vs.dxt[2]**2
  def solve(op,value):
   return ((1+beta)*value+beta*value[::-1])/(1+2*beta)
  new=jax.lax.custom_linear_solve(operator,old,solve=solve,transpose_solve=solve,symmetric=True)
  return new

 @veros_routine(supports_compilation=True)
 def set_diffusivities(state):
  if transport_diffusivity:
   vs=state.variables;vs.tke=update(vs.tke,at[2:-2,2:-2,:,vs.tau],transport_banks(state));vs.tke=update(vs.tke,at[...,vs.tau],utilities.enforce_boundaries(vs.tke[...,vs.tau],True))
  original_set(state)

 @veros_kernel
 def limited_vertmix(state):
  vs=state.variables;settings=state.settings
  assert settings.eq_of_state_type==1 and not settings.enable_partial_cells
  assert settings.dt_mom==settings.dt_tracer and settings.kappaH_min==0 and not settings.enable_kappaH_profile
  nominal=vs.kappaH;available=vs.tke[...,vs.tau]+settings.dt_mom*physical_shear(state);dt=settings.dt_tracer
  def trial(factor):
   local=copy(state);local._variables=copy(vs)
   with local.variables.unlock():local.variables.kappaH=nominal*factor[...,None]
   out=original_mix(local);temperature=out.temp[...,vs.taup1];salinity=out.salt[...,vs.taup1]
   rho=density.get_rho(local,salinity,temperature,npx.abs(vs.zt));fxa=-settings.grav/settings.rho_0/vs.dzw[:-1]*vs.maskW[...,:-1]
   buoyancy=fxa*(density.get_rho(local,salinity[...,1:],temperature[...,1:],npx.abs(vs.zt[:-1]))-rho[...,:-1])
   work=dt*nominal[...,:-1]*factor[...,None]*buoyancy
   return out,work
  positive=(nominal[...,:-1]>0)&vs.maskW[...,:-1];_,full_work=trial(npx.ones_like(available[...,0]));funded=npx.all((full_work<=available[...,:-1])|~positive,axis=-1)
  scale=npx.maximum(npx.max(npx.abs(available[...,:-1]),axis=-1),1e-30)
  def constraint(log_factor):
   _,work=trial(npx.exp(log_factor));margin=npx.max(npx.where(positive,(work-available[...,:-1])/scale[...,None],-1.),axis=-1)
   return npx.where(funded,log_factor,margin)
  def bracket(function,guess):
   def body(index,pair):
    lower,upper=pair;middle=(lower+upper)/2;feasible=function(middle)<=0
    return npx.where(feasible,middle,lower),npx.where(feasible,upper,middle)
   lower,_=jax.lax.fori_loop(0,root_iterations,body,(npx.full_like(guess,-700.),npx.zeros_like(guess)))
   return npx.where(funded,0.,lower)
  root=jax.lax.custom_root(constraint,npx.zeros_like(scale),bracket,lambda g,y:y/g(npx.ones_like(y)))
  factor=npx.where(funded,1.,npx.exp(root)*(1-feasible_margin));out,_=trial(factor)
  return KernelOutput(**dict(out._asdict(),kappaH=nominal*factor[...,None]))

 @veros_kernel
 def integrate_banks(state):
  vs=state.variables;settings=state.settings;dt=settings.dt_mom
  assert settings.alpha_tke==0 and not settings.enable_tke_hor_diffusion
  assert not settings.enable_tke_superbee_advection and not settings.enable_tke_upwind_advection
  available=vs.tke[...,vs.tau]+dt*physical_shear(state)
  work=dt*vs.kappaH*vs.Nsqr[...,vs.taup1];work=update(work,at[...,-1],0.)
  gamma=settings.c_eps*vs.sqrttke/vs.mxl;remaining=available-work;new=remaining/(1+dt*gamma)
  values=update(vs.tke,at[...,vs.taup1],npx.where(vs.maskW,new,vs.tke[...,vs.taup1]))
  return KernelOutput(tke=values,tke_diss=gamma*new,tke_surf_corr=npx.zeros_like(vs.tke_surf_corr))

 thermodynamics.vertmix_tempsalt=limited_vertmix;tke.integrate_tke_kernel=integrate_banks;tke.set_tke_diffusivities=set_diffusivities
 return dict(helper=ref(__file__),original_sources=[ref(thermodynamics.__file__),ref(tke.__file__),ref(numerics.__file__),ref(geometry.__file__)],replaced=['thermodynamics.vertmix_tempsalt','tke.integrate_tke_kernel','tke.set_tke_diffusivities'],transport_diffusivity=transport_diffusivity,root_iterations=root_iterations,feasible_margin=feasible_margin,production_sources_changed=False,scope='Explicit linear-EOS flat native research tile. Original friction/tracer solves remain called; finite actual flux work and physical new-gradient shear source fund W banks. BE numerical damping remains heat. No original native TKE adoption or global claim.',physical_shear=physical_shear,transport_banks=transport_banks,original_integrate=original_integrate)


def simulation(*,dt_seconds=3600.,energy_multiplier=1.,shear_amplitude=0.,prandtl=1.,unequal_banks=False):
 from veros import VerosSetup,veros_routine
 from veros.core.operators import numpy as npx,update,at
 class NativeEnergyTile(VerosSetup):
  @veros_routine
  def set_parameter(self,state):
   s=state.settings;s.identifier='native_finite_energy_v1';s.nx=s.ny=2;s.nz=4;s.dt_mom=s.dt_tracer=dt_seconds;s.runlen=dt_seconds;s.coord_degree=False;s.enable_cyclic_x=True;s.enable_streamfunction=False;s.eq_of_state_type=1;s.enable_conserve_energy=True;s.enable_tke=True;s.enable_eke=s.enable_idemix=False;s.enable_implicit_vert_friction=True;s.enable_hor_friction=False;s.enable_neutral_diffusion=s.enable_skew_diffusion=False;s.kappaH_min=s.kappaM_min=0.;s.enable_kappaH_profile=False;s.enable_Prandtl_tke=False;s.Prandtl_tke0=prandtl;s.alpha_tke=0.;s.enable_tke_hor_diffusion=False;s.enable_tke_superbee_advection=s.enable_tke_upwind_advection=False
  @veros_routine
  def set_grid(self,state):
   vs=state.variables;vs.dxt=npx.full_like(vs.dxt,1e5);vs.dyt=npx.full_like(vs.dyt,1e5);vs.dzt=npx.asarray([40.,60.,80.,120.])
  @veros_routine
  def set_coriolis(self,state):pass
  @veros_routine
  def set_topography(self,state):
   vs=state.variables;vs.kbot=update(vs.kbot,at[2:-2,2:-2],1)
  @veros_routine
  def set_initial_conditions(self,state):
   vs=state.variables;vs.temp=npx.ones_like(vs.temp)*npx.asarray([0.,4.,12.,24.])[None,None,:,None]*vs.maskT[...,None];vs.salt=npx.ones_like(vs.salt)*35*vs.maskT[...,None]
   center=npx.sum(vs.zt*vs.dzt)/npx.sum(vs.dzt);profile=shear_amplitude*(vs.zt-center)/100
   vs.u=npx.ones_like(vs.u)*profile[None,None,:,None]*vs.maskU[...,None]
   banks=energy_multiplier*npx.asarray([2e-6,3e-6,5e-6,1e-6]);vs.tke=npx.ones_like(vs.tke)*banks[None,None,:,None]*vs.maskW[...,None]
   if unequal_banks:vs.tke=update(vs.tke,at[3,2:-2],vs.tke[3,2:-2]*5)
  @veros_routine(supports_compilation=True)
  def set_forcing(self,state):pass
  @veros_routine
  def set_diagnostics(self,state):
   for d in state.diagnostics.values():d.output_frequency=d.sampling_frequency=None
  @veros_routine(supports_compilation=True)
  def after_timestep(self,state):pass
 model=NativeEnergyTile();model.setup();return model
