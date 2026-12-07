from pathlib import Path
import hashlib,json,time
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
root=Path('benchmarks/results/optimization-continuation');parent=root/'statistics-native.json';old=json.loads(parent.read_text());assert old['status']=='resource_stop'
assert len(old['checks'])>=13 and all(c['passed'] for c in old['checks'])
config=dict(old['config']);path=root/'statistics-forward-resume.json';start=time.perf_counter()
report=dict(status='running',config=config,parent_report=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
checks=Checks()
def save():
 report.update(seconds=time.perf_counter()-start,checks=checks.items,metrics=checks.metrics);write_result(path,report)
checks.on_update=save;save()
ocean=ResearchOcean(config,CASES['sensitivity_statistics']);response=Response(ocean,(2,4,6),config);point=jnp.zeros(3)
comparison=next(c['detail'] for c in old['checks'] if c['name']=='independent climate statistics')
climate=np.asarray(comparison['provider']);response.thresholds=jnp.asarray(climate[0]+2*np.sqrt(np.maximum(climate[1],1)))
replicas=np.stack([np.asarray(response.forward_statistics(point,seed=seed)) for seed in range(4)])
checks.close('reconstructed forward baseline',replicas.mean(0),comparison['forward'],rtol=1e-10,atol=1e-10)
assert checks.items[-1]['passed'],'Current ordinary forward model does not reproduce parent validation'
tangent=next(c['detail']['actual'] for c in old['checks'] if c['name']=='statistical forward/reverse derivative')
direction=jnp.arange(1,4,dtype=point.dtype);direction/=jnp.linalg.norm(direction)
def objective(z,seed):
 values=np.asarray(response.forward_statistics(z,seed=seed))
 return values[0,ocean.heat_index]+values[0,ocean.amoc_index]
checks.metrics['independent_derivatives']=[]
for epsilon in (0.1,0.03):
 differences=[]
 for seed in range(4,8):
  differences.append((objective(point+epsilon*direction,seed)-objective(point-epsilon*direction,seed))/(2*epsilon))
  checks.metrics['independent_derivatives'].append(dict(epsilon=epsilon,seed=seed,derivative=differences[-1]));save()
 mean,se=float(np.mean(differences)),float(np.std(differences,ddof=1)/2)
 detail=dict(epsilon=epsilon,derivative=mean,standard_error=se)
 checks.require(f'resolved climate finite difference {epsilon}',abs(mean)>3*se+1e-8,detail)
 checks.require(f'climate derivative confidence {epsilon}',abs(mean-tangent)<=3*se+0.02*abs(mean),dict(ad=tangent,**detail))
report['scope']='Completes the independent finite-difference audit using parent validated products; preserves original resource stop, configuration, and checks. No new implicit solve or adjoint.'
report['status']='passed' if all(c['passed'] for c in checks.items) else 'failed';save()
