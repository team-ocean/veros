from pathlib import Path
import time,hashlib,sys
from benchmarks.ad_demos.baseline import configure
configure()
from veros import runtime_settings
runtime_settings.device=sys.argv[1]
import jax,jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.finite_response import tangent_codec
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
from veros.ocean_response import OceanMap,canonical
config=dict(setup='adjusted_basin',physics='fixed',mode='study',steps=None,spinup_steps=0,neutral_policy='nonstable',device=sys.argv[1])
root=Path('benchmarks/results/optimization-m2/gpu-profile');root.mkdir(parents=True,exist_ok=True);path=root/f'api-profile-{sys.argv[1]}.json';start=time.perf_counter()
report=dict(status='running',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=str(root/'api-probe.py'),probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),measurements=[])
def save():
 report['seconds']=time.perf_counter()-start;write_result(path,report)
save();ocean=ResearchOcean(config,CASES['sensitivity_seasonal']);point=jnp.zeros(16);direction=point.at[2].set(.2).at[4].set(.1).at[6].set(.3)
(carry,parameters),(dc,dp)=jax.jvp(ocean.controls,(point,),(direction,));carry,parameters=ocean.controls(point)
adapter=OceanMap(ocean.prepared,parameters,ocean.observe,period_steps=1440)
pack,unpack=tangent_codec(dc)
def cycle(c,p,dc,dp,steps):
 c,d=adapter.advance_product(c,p,dc,dp,steps)
 return c,pack(d)
for steps in (32,1440):
 begin=time.perf_counter();compiled,columns=cycle(carry,parameters,dc,dp,steps);jax.block_until_ready((compiled,columns));first=time.perf_counter()-begin
 begin=time.perf_counter();compiled,columns=cycle(carry,parameters,dc,dp,steps);jax.block_until_ready((compiled,columns));repeat=time.perf_counter()-begin
 begin=time.perf_counter();host,product=carry,dc
 for _ in range(steps):host,product=adapter.tangent_step(host,parameters,product,dp)
 jax.block_until_ready((host,product));ordinary=time.perf_counter()-begin
 primal_diffs=[float(np.max(np.abs(np.asarray(a)-np.asarray(b)),initial=0)) for a,b in zip(jax.tree.leaves(host),jax.tree.leaves(compiled)) if jnp.issubdtype(a.dtype,jnp.inexact)]
 tangent_diffs=[float(np.max(np.abs(np.asarray(a)-np.asarray(b)),initial=0)) for a,b in zip(jax.tree.leaves(pack(product)),jax.tree.leaves(columns))]
 row=dict(steps=steps,compiled_first_seconds=first,compiled_repeat_seconds=repeat,host_seconds=ordinary,primal_max_error=max(primal_diffs),tangent_max_error=max(tangent_diffs),speedup=ordinary/repeat)
 report['measurements'].append(row);save();print(row,flush=True)
report['status']='completed';save()
