from pathlib import Path
from copy import copy
import hashlib,time
from benchmarks.ad_demos.baseline import configure
configure()
import jax,jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
from veros.core import eke,tke,momentum,thermodynamics,advection
from veros.routines import tracing_context
config=dict(setup='global_4deg',physics='default',mode='acceptance',steps=7,spinup_steps=360,neutral_policy='nonstable',ram_checkpoints=16,disk_checkpoints=0)
root=Path('benchmarks/results/optimization-m1/derivative-path');path=root/'tke-stages.json';start=time.perf_counter()
report=dict(status='running',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=str(root/'tke-stages-probe.py'),probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),measurements=[])
def save():
 report['seconds']=time.perf_counter()-start;write_result(path,report)
save();ocean=ResearchOcean(config,CASES['perturbation_trajectory']);response=Response(ocean,(2,3,6,7),config);provider=response.finite_provider();provider.activate('tangent');point=jnp.zeros(4);direction=jnp.arange(1,5,dtype=point.dtype);direction/=jnp.linalg.norm(direction)
_,(dc,dp)=jax.jvp(lambda z:provider.controls(z,0,0),(point,),(direction,));base,p=provider.controls(point,0,0);epsilon=1e-5;plus,pp=provider.controls(point+epsilon*direction,0,0);minus,pm=provider.controls(point-epsilon*direction,0,0)
names=('input_tke','sqrttke','mxl','forcing','implicit_tke','full_tke','advection_east','advection_north','advection_top')
def stages(c,parameters):
 with tracing_context():
  state=ocean.prepared._make_state(c.variables,parameters)
  with state.variables.unlock():
   ocean.sim.set_forcing(state);eke.set_eke_diffusivities(state);tke.set_tke_diffusivities(state);momentum.momentum(state);thermodynamics.thermodynamics(state);advection.calculate_velocity_on_wgrid(state);eke.integrate_eke(state)
  vs=state.variables
  forcing=vs.K_diss_v-vs.P_diss_v-vs.P_diss_adv-vs.P_diss_nonlin+vs.eke_diss_tke+vs.eke_diss_iw+vs.K_diss_bot
  full=tke.integrate_tke_kernel(state).tke[...,vs.taup1]
  passive=copy(state);passive._settings=copy(state.settings)
  with passive.settings.unlock():
   passive.settings.enable_tke_superbee_advection=False;passive.settings.enable_tke_upwind_advection=False
  implicit=tke.integrate_tke_kernel(passive).tke[...,vs.taup1]
  flux=advection.adv_flux_superbee_wgrid(state,vs.tke[...,vs.tau])
  return (vs.tke[...,vs.tau],vs.sqrttke,vs.mxl,forcing,implicit,full,*flux)
stages=jax.jit(stages);products=jax.jit(lambda c,p,dc,dp:jax.jvp(stages,(c,p),(dc,dp)))
wet=np.asarray(base.variables.maskW[2:-2,2:-2])>0;cell=(60,11,13)
for step in range(1,5):
 value,tangent=products(base,p,dc,dp);positive=stages(plus,pp);negative=stages(minus,pm);row=dict(step=step,fields={})
 for name,v,a,pv,mv in zip(names,value,tangent,positive,negative):
  v,a,pv,mv=[np.asarray(z[2:-2,2:-2]) for z in (v,a,pv,mv)];fd=(pv-mv)/(2*epsilon);idx=np.unravel_index(np.argmax(np.abs((fd-a)*wet)),a.shape)
  row['fields'][name]=dict(relative_error=float(np.linalg.norm((fd-a)[wet])/max(np.linalg.norm(a[wet]),1e-30)),largest_error_cell=list(map(int,idx)),value_at_cell=float(v[cell]),jvp_at_cell=float(a[cell]),fd_at_cell=float(fd[cell]),largest_error_jvp=float(a[idx]),largest_error_fd=float(fd[idx]))
 report['measurements'].append(row);save();print(step,[(name,row['fields'][name]['relative_error']) for name in names],flush=True)
 _,dc=provider.tangent_step(base,p,dc,dp);base,_=ocean.prepared.step(base,parameters=p);plus,_=ocean.prepared.step(plus,parameters=pp);minus,_=ocean.prepared.step(minus,parameters=pm)
 for c in (base,plus,minus):ocean.prepared.check_status(c)
report['status']='completed';save()
