from pathlib import Path
import sys,time,hashlib
from benchmarks.ad_demos.baseline import configure
configure()
from veros import runtime_settings
runtime_settings.device=sys.argv[1]
import jax,jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
config=dict(setup='global_4deg',physics='default',mode='study',steps=120,spinup_steps=0,neutral_policy='nonstable',device=sys.argv[1],ram_checkpoints=16,disk_checkpoints=0)
root=Path('benchmarks/results/optimization-m1/gpu-profile/four-cores');root.mkdir(parents=True,exist_ok=True)
path=root/f'global-profile-{sys.argv[1]}.json'
report=dict(status='running',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=str(root/'global-probe.py'),probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
write_result(path,report)
ocean=ResearchOcean(config,CASES['sensitivity_trajectory'])
snapshot=Path('benchmarks/results/optimization-m1/derivative-path/native-prepared-initial.npz')
with np.load(snapshot) as data:
 fields=set(data.files)-{'failure_code','failed_iteration'}
 assert set(ocean.initial.variables.fields())==fields
 initial=ocean.prepared.replace_variables(ocean.initial,**{n:jnp.asarray(data[n]) for n in fields})
 initial=initial._replace(failure_code=jnp.asarray(data['failure_code']),failed_iteration=jnp.asarray(data['failed_iteration']))
ocean.initial=initial
report['initial_snapshot']=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
response=Response(ocean,(2,3,6,7),config);provider=response.finite_provider();provider.activate('tangent')
point=jnp.zeros(4);direction=jnp.arange(1,5,dtype=point.dtype);direction/=jnp.linalg.norm(direction)
_,(dc,dp)=jax.jvp(lambda z:provider.controls(z,0,0),(point,),(direction,))
base,p=provider.controls(point,0,0)
start=time.perf_counter();_,warm=provider.tangent_step(base,p,dc,dp);forward,_=ocean.prepared.step(base,parameters=p);jax.block_until_ready((warm,forward))
report['compile_and_first_step_seconds']=time.perf_counter()-start
start=time.perf_counter()
for _ in range(120):
 _,dc=provider.tangent_step(base,p,dc,dp);base,_=ocean.prepared.step(base,parameters=p)
jax.block_until_ready((base,dc));report['forward_tangent_120_steps_seconds']=time.perf_counter()-start
ocean.prepared.check_status(base)
value,jvp=jax.jvp(ocean.observe,(base,),(dc,));report['observations']=np.asarray(value).tolist();report['directional_derivatives']=np.asarray(jvp).tolist()
arrays={}
for n in ('temp','salt','tke','u','v'):
 arrays[n]=np.asarray(getattr(base.variables,n));arrays[n+'_tangent']=np.asarray(getattr(dc.variables,n))
np.savez_compressed(root/f'global-output-{sys.argv[1]}.npz',**arrays)
report['status']='completed';write_result(path,report);print(report['compile_and_first_step_seconds'],report['forward_tangent_120_steps_seconds'],report['observations'],report['directional_derivatives'],flush=True)
