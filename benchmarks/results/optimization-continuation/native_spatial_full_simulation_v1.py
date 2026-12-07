"""Native finite-background-work research tile with explicit carried reservoir."""
def simulation(*,initial,dt_seconds):
 from veros import VerosSetup,veros_routine
 from veros.variables import Variable
 from veros.core.operators import numpy as npx,update,at
 class NativeEnergyTile(VerosSetup):
  @veros_routine
  def set_parameter(self,state):
   s=state.settings;s.identifier='native_capped_full_v1';s.nx=initial['u'].shape[0];s.ny=2;s.nz=4;s.dt_mom=s.dt_tracer=dt_seconds;s.runlen=dt_seconds;s.coord_degree=False;s.enable_cyclic_x=True;s.enable_streamfunction=False;s.eq_of_state_type=1;s.enable_conserve_energy=True;s.enable_tke=True;s.enable_eke=s.enable_idemix=False;s.enable_implicit_vert_friction=True;s.enable_hor_friction=False;s.enable_neutral_diffusion=s.enable_skew_diffusion=False;s.kappaH_min=s.kappaM_min=0.;s.enable_kappaH_profile=False;s.enable_Prandtl_tke=False;s.Prandtl_tke0=1.;s.alpha_tke=1.;s.enable_tke_hor_diffusion=False;s.enable_tke_superbee_advection=s.enable_tke_upwind_advection=False
   state.var_meta.update({
    name:Variable(name,dims,units,write_to_restart=True)
    for name,dims,units in (
     ('research_background_energy',('xt','yt','zw'),'m2 s-2'),
     ('research_background_kappa',('xt','yt','zw'),'m2 s-1'),
     ('research_background_work',('xt','yt','zw'),'m2 s-3'),
     ('research_background_factor',('xt','yt'),'1'),
     ('research_boundary_pe_flux',('xt','yt'),'W m-2'),
     ('research_capped_mean_energy', ('xt', 'yt', 'zw'), 'm2 s-2'),
     ('research_capped_mean_kappa', ('xt', 'yt', 'zw'), 'm2 s-1'),
     ('research_capped_mean_heat', ('xt', 'yt', 'zw'), 'm2 s-3'),
     ('research_capped_npre', ('xt', 'yt', 'zw'), 's-2'),
     ('research_capped_nmid', ('xt', 'yt', 'zw'), 's-2'),
     ('research_capped_trial_nmid', ('xt', 'yt', 'zw'), 's-2'),
     ('research_capped_trial_kappa', ('xt', 'yt', 'zw'), 'm2 s-1'),
     ('research_capped_postmix_temp', ('xt', 'yt', 'zt'), 'deg C'),
     ('research_capped_postmix_salt', ('xt', 'yt', 'zt'), 'g kg-1'),
     ('research_capped_postmix_n', ('xt', 'yt', 'zw'), 's-2'),
     ('research_capped_premix_temp', ('xt', 'yt', 'zt'), 'deg C'),
     ('research_capped_premix_salt', ('xt', 'yt', 'zt'), 'g kg-1'),
     ('research_capped_stage_u', ('xu', 'yt', 'zt'), 'm s-1'),
     ('research_capped_stage_v', ('xt', 'yu', 'zt'), 'm s-1'),
     ('research_capped_transport', (8*initial['u'].shape[0], 8*initial['u'].shape[0]), 's-1'),
     ('research_capped_trace', (512, 6), '1'),
     ('research_capped_root_residual', None, '1'),
     ('research_capped_RK_status', None, '1'),
     ('research_capped_RK_accepted', None, '1'),
     ('research_capped_RK_rejected', None, '1'),
     ('research_capped_minimum_stage_energy', None, '1'),
     ('research_pressure_provisional_u', ('xu', 'yt', 'zt'), 'm s-1'),
     ('research_pressure_provisional_v', ('xt', 'yu', 'zt'), 'm s-1'),
     ('research_pressure_uloc', ('xu', 'yt'), 'm2 s-2'),
     ('research_pressure_vloc', ('xt', 'yu'), 'm2 s-2'),
     ('research_pressure_rhs', ('xt', 'yt'), 's-2'))})
  @veros_routine
  def set_grid(self,state):
   vs=state.variables;vs.dxt=npx.full_like(vs.dxt,200000./state.settings.nx);vs.dyt=npx.full_like(vs.dyt,1e5);vs.dzt=npx.asarray([40.,60.,80.,120.])
  @veros_routine
  def set_coriolis(self,state):pass
  @veros_routine
  def set_topography(self,state):
   vs=state.variables;vs.kbot=update(vs.kbot,at[2:-2,2:-2],1)
  @veros_routine
  def set_initial_conditions(self,state):
   from veros.core import utilities
   vs=state.variables
   for name,mask in (('temp',vs.maskT),('salt',vs.maskT),('u',vs.maskU),('tke',vs.maskW),('w',vs.maskW)):
    field=getattr(vs,name);values=npx.asarray(initial[name])[:,None,:,None];field=update(field,at[2:-2,2:-2],npx.broadcast_to(values,field[2:-2,2:-2].shape));field=utilities.enforce_boundaries(field,True)*mask[...,None];setattr(vs,name,field)
   vs.research_background_energy=utilities.enforce_boundaries(update(vs.research_background_energy,at[2:-2,2:-2],npx.asarray(initial['bank'])[:,None,:]),True)
   vs.forc_temp_surface=utilities.enforce_boundaries(update(vs.forc_temp_surface,at[2:-2,2:-2],npx.asarray(initial['forcing']['temp'])[:,None]),True)
   vs.forc_salt_surface=utilities.enforce_boundaries(update(vs.forc_salt_surface,at[2:-2,2:-2],npx.asarray(initial['forcing']['salt'])[:,None]),True)
  @veros_routine(supports_compilation=True)
  def set_forcing(self,state):pass
  @veros_routine
  def set_diagnostics(self,state):
   for d in state.diagnostics.values():d.output_frequency=d.sampling_frequency=None
  @veros_routine(supports_compilation=True)
  def after_timestep(self,state):pass
 model=NativeEnergyTile();model.setup();return model
