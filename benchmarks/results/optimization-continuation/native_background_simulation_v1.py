"""Native finite-background-work research tile with explicit carried reservoir."""
def simulation(*,dt_seconds=14.0625,energy_multiplier=0.,shear_amplitude=0.,prandtl=1.,unequal_banks=False):
 from veros import VerosSetup,veros_routine
 from veros.variables import Variable
 from veros.core.operators import numpy as npx,update,at
 class NativeEnergyTile(VerosSetup):
  @veros_routine
  def set_parameter(self,state):
   s=state.settings;s.identifier='native_background_v5';s.nx=s.ny=2;s.nz=4;s.dt_mom=s.dt_tracer=dt_seconds;s.runlen=dt_seconds;s.coord_degree=False;s.enable_cyclic_x=True;s.enable_streamfunction=False;s.eq_of_state_type=1;s.enable_conserve_energy=True;s.enable_tke=True;s.enable_eke=s.enable_idemix=False;s.enable_implicit_vert_friction=True;s.enable_hor_friction=False;s.enable_neutral_diffusion=s.enable_skew_diffusion=False;s.kappaH_min=s.kappaM_min=0.;s.enable_kappaH_profile=False;s.enable_Prandtl_tke=False;s.Prandtl_tke0=prandtl;s.alpha_tke=1.;s.enable_tke_hor_diffusion=False;s.enable_tke_superbee_advection=s.enable_tke_upwind_advection=False
   state.var_meta.update({
    name:Variable(name,dims,units,write_to_restart=True)
    for name,dims,units in (
     ('research_background_energy',('xt','yt','zw'),'m2 s-2'),
     ('research_background_kappa',('xt','yt','zw'),'m2 s-1'),
     ('research_background_work',('xt','yt','zw'),'m2 s-3'),
     ('research_background_factor',('xt','yt'),'1'),
     ('research_boundary_pe_flux',('xt','yt'),'W m-2'))})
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
