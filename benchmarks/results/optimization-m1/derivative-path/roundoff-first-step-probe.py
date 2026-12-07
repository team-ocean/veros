from pathlib import Path
import sys, time, hashlib, gc, ctypes
from benchmarks.ad_demos.baseline import configure
configure("gpu")
import jax, jax.numpy as jnp, numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
from veros.setups.global_4deg import GlobalFourDegreeSetup
steps=int(sys.argv[1])
variant=f'roundoff-first-step-{steps}-gpu'
changes = {}
config = dict(setup='global_4deg',physics='default',mode='study',steps=steps,spinup_steps=360,neutral_policy='nonstable',ram_checkpoints=16,disk_checkpoints=0,device='gpu')
root=Path('benchmarks/results/optimization-m1/derivative-path')
path=root/f'long-ablation-{variant}.json'
start=time.perf_counter()
report=dict(status='running',config=config,changes=changes,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=str(root/'roundoff-first-step-probe.py'),probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),measurements=[])
def save():
 report['seconds']=time.perf_counter()-start;write_result(path,report)
save()
from veros import veros_kernel,KernelOutput
from veros.core import tke
from veros.core.operators import numpy as npx,update,at
native_tke=tke.integrate_tke_kernel
@veros_kernel
def projected_tke(state):
 out=native_tke(state)
 values=out.tke[...,state.variables.taup1]
 threshold=64*npx.finfo(values.dtype).eps*npx.max(npx.abs(values),axis=-1)
 surface=npx.where(npx.abs(values[...,-1])<=threshold,0,values[...,-1])
 return KernelOutput(**dict(out._asdict(),tke=update(out.tke,at[:,:,-1,state.variables.taup1],surface)))
tke.integrate_tke_kernel=projected_tke
report['numerical_policy']=dict(scope='Surface TKE magnitudes below 64 float64 epsilons times the local vertical-column energy scale are projected to zero after integration.',settings_changed=False)
original=GlobalFourDegreeSetup.__init__
def initialize(self,*args,override=None,**kwargs):
 override=dict(override or {});override.update(changes);return original(self,*args,override=override,**kwargs)
GlobalFourDegreeSetup.__init__=initialize
altered=dict(config,spinup_steps=0)
ocean=ResearchOcean(altered,CASES['perturbation_trajectory'])
snapshot=root/'native-prepared-initial.npz'
with np.load(snapshot) as data:
 fields=set(data.files)-{'failure_code','failed_iteration'}
 assert set(ocean.initial.variables.fields())==fields
 initial=ocean.prepared.replace_variables(ocean.initial,**{name:jnp.asarray(data[name]) for name in fields})
 initial=initial._replace(failure_code=jnp.asarray(data['failure_code']),failed_iteration=jnp.asarray(data['failed_iteration']))
values=initial.variables.tke
threshold=64*jnp.finfo(values.dtype).eps*jnp.max(jnp.abs(values),axis=2)
surface=jnp.where(jnp.abs(values[:,:,-1,:])<=threshold,0,values[:,:,-1,:])
cleaned=values.at[:,:,-1,:].set(surface)
report['initial_projection_max_error']=float(jnp.max(jnp.abs(cleaned-values)))
ocean.initial=ocean.prepared.replace_variables(initial,tke=cleaned)
report.update(response_settings=dict(ocean.sim.state.settings.items()),preparation='Native 360-day prepared carry restored from the complete saved state for the altered response operator.',native_prepared_initial_snapshot=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()))
response=Response(ocean,(2,3,6,7),altered);provider=response.finite_provider();provider.activate('tangent')
point=jnp.zeros(4);direction=jnp.arange(1,5,dtype=point.dtype);direction/=jnp.linalg.norm(direction)
_,(dc,dp)=jax.jvp(lambda z:provider.controls(z,0,0),(point,),(direction,))
base,p=provider.controls(point,0,0)
epsilons=(1e-6,)
pairs=[(epsilon,*provider.controls(point+epsilon*direction,0,0),*provider.controls(point-epsilon*direction,0,0)) for epsilon in epsilons]
report['branch_events']=[];report['divergence_events']=[]
@jax.jit
def measure(base,plus,minus,dc,epsilon):
 b,p,m=base.variables,plus.variables,minus.variables
 tw=b.maskW[2:-2,2:-2]>0;tt=b.maskT[2:-2,2:-2]>0
 ice=tt[:,:,-1]&((p.temp[2:-2,2:-2,-1,p.tau]>=-1.8)!=(m.temp[2:-2,2:-2,-1,m.tau]>=-1.8))
 energy=tw&((p.tke[2:-2,2:-2,:,p.tau]>0)!=(m.tke[2:-2,2:-2,:,m.tau]>0))
 density=tw&((p.Nsqr[2:-2,2:-2,:,p.tau]>0)!=(m.Nsqr[2:-2,2:-2,:,m.tau]>0))
 errors=[];norms=[]
 for name,wet in [('temp',tt),('salt',tt),('tke',tw)]:
  a=getattr(dc.variables,name)[2:-2,2:-2,:,b.tau];f=(getattr(p,name)[2:-2,2:-2,:,p.tau]-getattr(m,name)[2:-2,2:-2,:,m.tau])/(2*epsilon)
  norms.append(npx.sqrt(npx.sum(npx.where(wet,a*a,0))));errors.append(npx.sqrt(npx.sum(npx.where(wet,(f-a)**2,0)))/npx.maximum(norms[-1],1e-30))
 return npx.array([npx.sum(ice),npx.sum(energy),npx.sum(density),*errors,*norms])
def snapshot(step,label,carry,parameters,tangent=None):
 target=root/f'roundoff-first-step-state-{step}-{label}.npz'
 arrays={n:np.asarray(getattr(carry.variables,n)) for n in carry.variables.fields()}
 arrays.update(failure_code=np.asarray(carry.failure_code),failed_iteration=np.asarray(carry.failed_iteration))
 arrays.update({f'parameter_{n}':np.asarray(v) for n,v in parameters.items() if v is not None})
 if tangent is not None:arrays.update({f'tangent_{n}':np.asarray(getattr(tangent.variables,n)) for n in tangent.variables.fields() if getattr(tangent.variables,n).dtype!=jax.dtypes.float0})
 np.savez_compressed(target,**arrays)
 return dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
recorded=set()
for step in range(1,steps+1):
 _,dc=provider.tangent_step(base,p,dc,dp);base,_=ocean.prepared.step(base,parameters=p)
 epsilon,plus,pp,minus,pm=pairs[0]
 plus,_=ocean.prepared.step(plus,parameters=pp);minus,_=ocean.prepared.step(minus,parameters=pm);pairs=[(epsilon,plus,pp,minus,pm)]
 for c in (base,plus,minus):ocean.prepared.check_status(c)
 values=np.asarray(measure(base,plus,minus,dc,epsilon))
 row=dict(step=step,epsilon=epsilon,ice_disagreements=int(values[0]),tke_sign_disagreements=int(values[1]),stratification_sign_disagreements=int(values[2]),field_relative_errors=dict(zip(('temp','salt','tke'),[float(v) for v in values[3:6]])),field_jvp_norms=dict(zip(('temp','salt','tke'),[float(v) for v in values[6:9]])))
 if any(values[:3]):report['branch_events'].append(row)
 kinds=[name for name,v in zip(('ice','tke','stratification'),values[:3]) if v and name not in recorded]
 if any(values[3:6]>.01) and 'field_divergence' not in recorded:kinds.append('field_divergence');report['divergence_events'].append(row)
 if kinds:
  recorded.update(kinds);row['first_events']=kinds
  row['snapshots']=[snapshot(step,'base',base,p,dc),snapshot(step,'plus',plus,pp),snapshot(step,'minus',minus,pm)]
  report['measurements'].append(row);save();print('FIRST',row,flush=True)
 if step in (519,520,521):
  row['snapshots']=[snapshot(step,'base',base,p,dc),snapshot(step,'plus',plus,pp),snapshot(step,'minus',minus,pm)]
 if step<=7 or step%120==0 or step in (519,520,521):
  value,jvp=jax.jvp(ocean.observe,(base,),(dc,));fd=(ocean.observe(plus)-ocean.observe(minus))/(2*epsilon)
  row.update(heat_jvp=float(jvp[ocean.heat_index]),heat_fd=float(fd[ocean.heat_index]),amoc_jvp=float(jvp[ocean.amoc_index]),amoc_fd=float(fd[ocean.amoc_index]))
  report['measurements'].append(row);save();print(row,flush=True)
report['status']='completed';save()
