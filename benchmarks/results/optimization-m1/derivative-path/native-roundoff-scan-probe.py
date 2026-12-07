from pathlib import Path
import hashlib,time
from benchmarks.ad_demos.baseline import configure
configure('gpu')
import jax,jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
root=Path('benchmarks/results/optimization-m1/derivative-path');path=root/'native-roundoff-scan.json'
config=dict(setup='global_4deg',physics='default',mode='study',steps=3600,spinup_steps=360,neutral_policy='nonstable',ram_checkpoints=16,disk_checkpoints=0,device='gpu')
start=time.perf_counter();report=dict(status='running',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),measurements=[],interior_events=[],primal_sign_disagreement_events=[])
def save():
 report['seconds']=time.perf_counter()-start;write_result(path,report)
save();ocean=ResearchOcean(dict(config,spinup_steps=0),CASES['perturbation_trajectory'])
source=root/'native-prepared-initial.npz'
with np.load(source) as d:
 ocean.initial=ocean.prepared.replace_variables(ocean.initial,**{n:jnp.asarray(d[n]) for n in ocean.initial.variables.fields()})._replace(failure_code=jnp.asarray(d['failure_code']),failed_iteration=jnp.asarray(d['failed_iteration']))
report['prepared_snapshot']=dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest())
provider=Response(ocean,(2,3,6,7),config).finite_provider();provider.activate('tangent')
point=jnp.zeros(4);direction=jnp.arange(1,5,dtype=point.dtype);direction/=jnp.linalg.norm(direction)
_,(dc,dp)=jax.jvp(lambda z:provider.controls(z,0,0),(point,),(direction,));base,p=provider.controls(point,0,0)
@jax.jit
def measure(c,linearized):
 t=c.variables.tke[2:-2,2:-2,:,c.variables.tau];other=linearized.variables.tke[2:-2,2:-2,:,linearized.variables.tau];wet=c.variables.maskW[2:-2,2:-2]>0
 threshold=64*jnp.finfo(t.dtype).eps*jnp.max(jnp.abs(t),axis=2,keepdims=True);small=wet&(t!=0)&(jnp.abs(t)<=threshold)
 return jnp.array([jnp.sum(small[:,:,-1]),jnp.sum(small[:,:,:-1]),jnp.sum(wet&((t>0)!=(other>0))),jnp.max(jnp.where(wet,jnp.abs(t-other),0)),jnp.min(jnp.where(wet&(t!=0),jnp.abs(t),jnp.inf))])
for step in range(1,3601):
 linearized,dc=provider.tangent_step(base,p,dc,dp);base,_=ocean.prepared.step(base,parameters=p);ocean.prepared.check_status(base)
 values=np.asarray(measure(base,linearized));row=dict(step=step,small_surface_count=int(values[0]),small_interior_count=int(values[1]),primal_positive_sign_disagreements=int(values[2]),primal_tke_max_error=float(values[3]),minimum_nonzero_tke=float(values[4]))
 if row['small_interior_count']:
  report['interior_events'].append(row)
  if len(report['interior_events'])<=3:
   target=root/f'native-roundoff-interior-state-{step}.npz';np.savez_compressed(target,**{n:np.asarray(getattr(base.variables,n)) for n in base.variables.fields()},failure_code=np.asarray(base.failure_code),failed_iteration=np.asarray(base.failed_iteration))
   row['snapshot']=dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
 if row['primal_positive_sign_disagreements']:report['primal_sign_disagreement_events'].append(row)
 if step<=7 or step%120==0:report['measurements'].append(row);save();print(row,flush=True)
report['status']='completed';save()
