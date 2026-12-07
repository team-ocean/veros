"""One independent forward sweep retaining all three statistical responses."""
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
root=Path('benchmarks/results/optimization-continuation/periodic-moments');path=root/'forward.json';parent=root/'root.json';previous=json.loads(parent.read_text());assert previous['status']=='passed'
config=previous['config'];start=time.perf_counter();report=dict(status='running',config=config,parent_report=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),evaluations=[])
assert report['provenance']['source_sha256']==previous['provenance']['source_sha256']
checks=Checks()
def save():
 report.update(seconds=time.perf_counter()-start,checks=checks.items,metrics=checks.metrics);write_result(path,report)
checks.on_update=save;save()
old=json.loads(Path(previous['reference_report']['path']).read_text());reference=np.asarray(next(c['detail']['provider'] for c in old['checks'] if c['name']=='independent climate statistics'))
ocean=ResearchOcean(config,CASES['sensitivity_statistics']);response=Response(ocean,(2,4,6),config);response.thresholds=jnp.asarray(reference[0]+2*np.sqrt(np.maximum(reference[1],1)))
point=jnp.zeros(3);direction=jnp.arange(1,4,dtype=point.dtype);direction/=jnp.linalg.norm(direction)
checks.metrics['direction']=np.asarray(direction).tolist()
for epsilon in (0.1,0.03):
 for seed in range(4,8):
  for sign in (-1,1):
   values=np.asarray(response.forward_statistics(point+sign*epsilon*direction,seed=seed))
   checks.require(f'finite forward statistics {epsilon} {seed} {sign}',np.isfinite(values).all(),dict(shape=list(values.shape)))
   report['evaluations'].append(dict(epsilon=epsilon,seed=seed,sign=sign,statistics=values.tolist()));save();print(epsilon,seed,sign,flush=True)
checks.metrics['differences']=[]
for epsilon in (0.1,0.03):
 differences=[]
 for seed in range(4,8):
  minus,plus=[np.asarray(next(r['statistics'] for r in report['evaluations'] if r['epsilon']==epsilon and r['seed']==seed and r['sign']==sign)) for sign in (-1,1)]
  differences.append((plus-minus)/(2*epsilon))
 differences=np.asarray(differences)
 checks.metrics['differences'].append(dict(epsilon=epsilon,mean=differences.mean(0).tolist(),standard_error=(differences.std(0,ddof=1)/2).tolist(),scalar_objectives=[dict(row=row,mean=float(np.mean(differences[:,row,ocean.heat_index]+differences[:,row,ocean.amoc_index])),standard_error=float(np.std(differences[:,row,ocean.heat_index]+differences[:,row,ocean.amoc_index],ddof=1)/2)) for row in range(3)]))
report['scope']='Ordinary forward integrations with original burn-in, window, phase and seed budgets, retaining all mean/variance/event outputs for independent derivative checks.'
report['status']='passed' if all(c['passed'] for c in checks.items) else 'failed';save()
