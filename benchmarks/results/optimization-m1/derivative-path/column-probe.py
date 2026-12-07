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
root=Path('benchmarks/results/optimization-m1/derivative-path');path=root/'tke-column.json';start=time.perf_counter();snapshot=root/'native-prepared-initial.npz'
report=dict(status='running',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=str(root/'column-probe.py'),probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),initial_snapshot=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()),measurements=[])
def save():
 report['seconds']=time.perf_counter()-start;write_result(path,report)
save();ocean=ResearchOcean(dict(config,spinup_steps=0),CASES['perturbation_trajectory'])
with np.load(snapshot) as data:
 fields=set(data.files)-{'failure_code','failed_iteration'}
 assert set(ocean.initial.variables.fields())==fields
 ocean.initial=ocean.prepared.replace_variables(ocean.initial,**{name:jnp.asarray(data[name]) for name in fields})
 ocean.initial=ocean.initial._replace(failure_code=jnp.asarray(data['failure_code']),failed_iteration=jnp.asarray(data['failed_iteration']))
response=Response(ocean,(2,3,6,7),config);provider=response.finite_provider();point=jnp.zeros(4);direction=jnp.arange(1,5,dtype=point.dtype);direction/=jnp.linalg.norm(direction);epsilon=1e-5
base,p=provider.controls(point,0,0);plus,pp=provider.controls(point+epsilon*direction,0,0);minus,pm=provider.controls(point-epsilon*direction,0,0)
ix,iy=62,13;settings=ocean.sim.state.settings;dt=settings.dt_mom;ceps=settings.c_eps;alpha=settings.alpha_tke
report['horizontal_tke_diffusion']=settings.enable_tke_hor_diffusion
@jax.jit
def column(c,parameters):
 with tracing_context():
  state=ocean.prepared._make_state(c.variables,parameters)
  with state.variables.unlock():
   ocean.sim.set_forcing(state);eke.set_eke_diffusivities(state);tke.set_tke_diffusivities(state);momentum.momentum(state);thermodynamics.thermodynamics(state);advection.calculate_velocity_on_wgrid(state);eke.integrate_eke(state)
  vs=state.variables
  forc=vs.K_diss_v-vs.P_diss_v-vs.P_diss_adv-vs.P_diss_nonlin+vs.eke_diss_tke+vs.eke_diss_iw+vs.K_diss_bot
  passive=copy(state);passive._settings=copy(state.settings)
  with passive.settings.unlock():passive.settings.enable_tke_superbee_advection=False;passive.settings.enable_tke_upwind_advection=False
  sol=tke.integrate_tke_kernel(passive).tke[ix,iy,:,vs.taup1]
  return vs.tke[ix,iy,:,vs.tau],vs.sqrttke[ix,iy],vs.mxl[ix,iy],vs.kappaM[ix,iy],forc[ix,iy],vs.forc_tke_surface[ix,iy],sol
wet=np.asarray(base.variables.maskW[ix,iy])>0;dzt=np.asarray(base.variables.dzt);dzw=np.asarray(base.variables.dzw);bottom=int(base.variables.kbot[ix,iy])-1
for step in range(1,5):
 states=[]
 for c,parameters in ((base,p),(plus,pp),(minus,pm)):
  old,q,mxl,km,forc,surface,native=[np.asarray(v) for v in column(c,parameters)]
  delta=dt/dzt[1:]*alpha*.5*(km[:-1]+km[1:]);a=np.zeros_like(old);b=np.ones_like(old);cc=np.zeros_like(old)
  a[1:-1]=-delta[:-1]/dzw[1:-1];a[-1]=-delta[-1]/(.5*dzw[-1]);cc[:-1]=-delta/dzw[:-1]
  damping=dt*ceps*q/mxl;b[1:-1]+=(delta[1:]+delta[:-1])/dzw[1:-1]+damping[1:-1];b[-1]+=delta[-1]/(.5*dzw[-1])+damping[-1];b[bottom]=1+delta[bottom]/dzw[bottom]+damping[bottom];a[bottom]=0
  rhs=old+dt*forc;rhs[-1]+=dt*surface/(.5*dzw[-1]);matrix=np.diag(b[wet])+np.diag(a[wet][1:],-1)+np.diag(cc[wet][:-1],1)
  solution=np.linalg.solve(matrix,rhs[wet]);corrected=matrix.copy();corrected[-1,-1]-=damping[-1]
  corrected_solution=np.linalg.solve(corrected,rhs[wet]);native_compare=np.maximum(solution[-1],0);comparison=solution.copy();comparison[-1]=native_compare
  states.append(dict(surface_tke=float(old[-1]),surface_sqrt_tke=float(q[-1]),surface_mixing_length=float(mxl[-1]),surface_damping=float(damping[-1]),surface_diagonal=float(b[-1]),matrix_condition=float(np.linalg.cond(matrix)),native_max_error=float(np.max(np.abs(comparison-native[wet]))),cell_solution=float(solution[-2]),native_cell_solution=float(native[-2]),zero_surface_damping_cell_solution=float(corrected_solution[-2]),native_equation_residual=float(np.max(np.abs(matrix@solution-rhs[wet])))))
 row=dict(step=step,states=states,native_cell_fd=(states[1]['native_cell_solution']-states[2]['native_cell_solution'])/(2*epsilon),numpy_cell_fd=(states[1]['cell_solution']-states[2]['cell_solution'])/(2*epsilon),zero_surface_damping_cell_fd=(states[1]['zero_surface_damping_cell_solution']-states[2]['zero_surface_damping_cell_solution'])/(2*epsilon))
 report['measurements'].append(row);save();print(step,row['native_cell_fd'],row['zero_surface_damping_cell_fd'],[s['surface_tke'] for s in states],[s['surface_damping'] for s in states],flush=True)
 base,_=ocean.prepared.step(base,parameters=p);plus,_=ocean.prepared.step(plus,parameters=pp);minus,_=ocean.prepared.step(minus,parameters=pm)
 for c in (base,plus,minus):ocean.prepared.check_status(c)
report['status']='completed';save()
