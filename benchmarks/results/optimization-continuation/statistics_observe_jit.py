"""Test observation fusion before adding a new climate integration loop."""
from pathlib import Path
import time,json,hashlib
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax,jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.__main__ import write_result
path=Path(__file__).parent/'statistics-observe-jit.json';assert not path.exists();start=time.perf_counter()
config=dict(setup='adjusted_basin',physics='fixed',mode='study',steps=None,spinup_steps=0,neutral_policy='nonstable')
report=dict(status='running',config=config,provenance=collect(config,source_directory=path.parent/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());checks=Checks()
def save():report.update(seconds=time.perf_counter()-start,checks=checks.items,metrics=checks.metrics);write_result(path,report)
checks.on_update=save;save()
ocean=ResearchOcean(config,CASES['observation_statistics']);response=Response(ocean,(2,4,6,8,9),config)
response.thresholds=jnp.asarray(json.loads((path.parent/'statistics-sensitivity/result.json').read_text())['metrics']['climate_event_thresholds'])
response.burnin_steps=0;response.windows=1
points=[jnp.array([.01,-.005,.015,-.01,.02])*s for s in (1,-1,.3,-.3)]
ordinary=ocean.observe;compiled=jax.jit(ordinary)
def evaluate(observe):
 ocean.observe=observe
 return np.stack([np.asarray(jax.block_until_ready(response.forward_statistics(point,seed=71+i))) for i,point in enumerate(points)])
a=evaluate(ordinary);b=evaluate(compiled)
checks.close('same four one-year moment arrays',a,b,rtol=1e-10,atol=1e-10)
report['timings']=[]
for _ in range(3):
 begin=time.perf_counter();evaluate(ordinary);host=time.perf_counter()-begin
 begin=time.perf_counter();evaluate(compiled);fused=time.perf_counter()-begin
 report['timings'].append(dict(host_observe_seconds=host,compiled_observe_seconds=fused,speedup=host/fused));save()
report['status']='passed' if all(c['passed'] for c in checks.items) else 'failed'
report['scope']='Four one-year ordinary trajectories and three paired timing repeats on two CPU cores. Only observation evaluation is compiled; timestep advancement and sampling are identical. No acceptance burn-in or long-climate claim.';save()
