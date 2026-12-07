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
root=Path('benchmarks/results/optimization-continuation');parent=root/'statistics-forward-resume.json';earlier=json.loads(parent.read_text());assert earlier['status']=='resource_stop'
assert next(c['passed'] for c in earlier['checks'] if c['name']=='reconstructed forward baseline')
original_path=Path(earlier['parent_report']['path']);assert hashlib.sha256(original_path.read_bytes()).hexdigest()==earlier['parent_report']['sha256'];original=json.loads(original_path.read_text())
config=earlier['config'];provenance=collect(config,source_directory=root/'sources')
forward_sources=[p for p in provenance['source_sha256'] if p.startswith('veros/') and p not in ('veros/statistics.py','veros/remapping.py')]+['benchmarks/ad_demos/responses.py','benchmarks/ad_demos/research_ocean.py','benchmarks/ad_demos/adjusted_basin.py']
assert all(provenance['source_sha256'][p]==earlier['provenance']['source_sha256'][p] for p in forward_sources),'Forward source changed since reproduced baseline'
path=root/'statistics-forward-complete.json';start=time.perf_counter();report=dict(status='running',config=config,parent_report=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),original_report=earlier['parent_report'],provenance=provenance,verified_forward_sources=forward_sources,probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
checks=Checks();checks.metrics['independent_derivatives']=list(earlier.get('metrics',{}).get('independent_derivatives',[]))
def save():
 report.update(seconds=time.perf_counter()-start,checks=checks.items,metrics=checks.metrics);write_result(path,report)
checks.on_update=save;save()
ocean=ResearchOcean(config,CASES['sensitivity_statistics']);response=Response(ocean,(2,4,6),config);point=jnp.zeros(3)
comparison=next(c['detail'] for c in original['checks'] if c['name']=='independent climate statistics');climate=np.asarray(comparison['provider']);response.thresholds=jnp.asarray(climate[0]+2*np.sqrt(np.maximum(climate[1],1)))
tangent=next(c['detail']['actual'] for c in original['checks'] if c['name']=='statistical forward/reverse derivative')
direction=jnp.arange(1,4,dtype=point.dtype);direction/=jnp.linalg.norm(direction)
def objective(z,seed):
 values=np.asarray(response.forward_statistics(z,seed=seed));return values[0,ocean.heat_index]+values[0,ocean.amoc_index]
for epsilon in (0.1,0.03):
 for seed in range(4,8):
  samples=checks.metrics['independent_derivatives']
  if any(s['epsilon']==epsilon and s['seed']==seed for s in samples):continue
  derivative=(objective(point+epsilon*direction,seed)-objective(point-epsilon*direction,seed))/(2*epsilon)
  samples.append(dict(epsilon=epsilon,seed=seed,derivative=derivative));save();print(epsilon,seed,derivative,flush=True)
 differences=[s['derivative'] for s in checks.metrics['independent_derivatives'] if s['epsilon']==epsilon]
 assert len(differences)==4
 mean,se=float(np.mean(differences)),float(np.std(differences,ddof=1)/2);detail=dict(epsilon=epsilon,derivative=mean,standard_error=se)
 checks.require(f'resolved climate finite difference {epsilon}',abs(mean)>3*se+1e-8,detail)
 checks.require(f'climate derivative confidence {epsilon}',abs(mean-tangent)<=3*se+0.02*abs(mean),dict(ad=tangent,**detail))
report['scope']='Completes only missing ordinary forward ensemble samples, with the original products and baseline reconstruction preserved and forward source hashes checked.'
report['status']='passed' if all(c['passed'] for c in checks.items) else 'failed';save()
