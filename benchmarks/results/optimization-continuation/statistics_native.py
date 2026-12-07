from pathlib import Path
import hashlib,time
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax,jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
root=Path('benchmarks/results/optimization-continuation');path=root/'statistics-native.json'
config=dict(setup='adjusted_basin',physics='fixed',mode='study',steps=None,spinup_steps=0,neutral_policy='nonstable',ram_checkpoints=64,disk_checkpoints=0,device='cpu')
start=time.perf_counter();report=dict(status='running',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
checks=Checks()
def save():
 report.update(seconds=time.perf_counter()-start,checks=checks.items,metrics=checks.metrics);write_result(path,report)
checks.on_update=save;save()
ocean=ResearchOcean(config,CASES['sensitivity_statistics']);response=Response(ocean,(2,4,6),config);point=jnp.zeros(3)
response.validate(point,checks)
function=response.function(lambda values,z:values[0,ocean.heat_index]+values[0,ocean.amoc_index])
response.audit(function,point,checks,lambda z,seed:response.forward_statistics(z,seed=seed)[0,ocean.heat_index]+response.forward_statistics(z,seed=seed)[0,ocean.amoc_index])
report['status']='passed' if all(c['passed'] for c in checks.items) else 'failed';save()
