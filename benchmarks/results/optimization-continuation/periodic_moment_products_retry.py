"""Staged native moment products with an exactly keyed, verified root snapshot."""
from pathlib import Path
import hashlib,json,sys,time
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax,jax.numpy as jnp,numpy as np
from veros.adjustment import ImplicitResponse
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
root=Path('benchmarks/results/optimization-continuation/periodic-moments');stage=sys.argv[1]
assert stage in ('root','variance','event')
path=root/(stage+'-retry.json');assert not path.exists()
config=dict(setup='adjusted_basin',physics='fixed',mode='study',steps=None,spinup_steps=0,neutral_policy='nonstable',ram_checkpoints=64,disk_checkpoints=0,device='cpu')
start=time.perf_counter();report=dict(status='running',stage=stage,config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
checks=Checks()
def save():
 report.update(seconds=time.perf_counter()-start,checks=checks.items,metrics=checks.metrics);write_result(path,report)
checks.on_update=save;save()
parent=Path('benchmarks/results/optimization-continuation/statistics-native.json');old=json.loads(parent.read_text());assert all(c['passed'] for c in old['checks'])
report['reference_report']=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
reference=np.asarray(next(c['detail']['provider'] for c in old['checks'] if c['name']=='independent climate statistics'))
if stage!='root':
 root_report=root/'root.json';earlier=json.loads(root_report.read_text());assert earlier['status']=='passed'
 assert earlier['provenance']['source_sha256']==report['provenance']['source_sha256'],'Numerical source changed since the cached root'
 report['root_report']=dict(path=str(root_report),sha256=hashlib.sha256(root_report.read_bytes()).hexdigest())
 snapshot=Path(earlier['root_snapshot']['path']);assert hashlib.sha256(snapshot.read_bytes()).hexdigest()==earlier['root_snapshot']['sha256']
 with np.load(snapshot) as data:restored={k:data[k] for k in data.files}
 original_solve=ImplicitResponse.solve
 report['root_reuses']=0
 def solve(self,inputs):
  inputs=np.asarray(inputs);key=hashlib.sha256(inputs.tobytes()).digest()
  if key not in self.cache:
   assert np.array_equal(inputs,restored['inputs']),'Cached inputs differ from the requested ordinary-model inputs'
   assert np.array_equal(np.asarray(self.initial(inputs)),restored['initial_state']),'Initial coordinates differ'
   residual=float(np.max(abs(restored['state']-np.asarray(self.mapping(restored['state'],inputs)))))
   assert residual<self.tolerance*0.1,'Cached state does not resolve the current equation'
   observations=np.asarray(self.observe(restored['state'],inputs))
   assert np.allclose(observations,restored['observations'],rtol=1e-11,atol=1e-11),'Cached phase observations changed'
   self.cache[key]=dict(earlier['root_metadata'],**dict(restored,observations=observations,residual=residual))
   report['root_reuses']+=1;report['verified_cached_residual']=residual;save()
  return original_solve(self,inputs)
 ImplicitResponse.solve=solve
ocean=ResearchOcean(config,CASES['sensitivity_statistics']);response=Response(ocean,(2,4,6),config);point=jnp.zeros(3)
response.thresholds=jnp.asarray(reference[0]+2*np.sqrt(np.maximum(reference[1],1)))
if stage=='root':
 result=response.adjusted(point)
 checks.close('reconstructed invariant statistics',result['observations'],reference,rtol=1e-10,atol=1e-10)
 response.check_adjustment(point,result,checks)
 assert all(c['passed'] for c in checks.items)
 adapters=list(ocean.prepared._adjusted_responses.values());assert len(adapters)==1
 adapter,engine=adapters[0];assert len(engine.cache)==1
 cached=next(iter(engine.cache.values()));assert cached['converged']
 arrays={key:cached[key] for key in ('state','inputs','initial_state','observations')}
 snapshot=root/'adjusted-root.npz';np.savez_compressed(snapshot,**arrays)
 report['root_snapshot']=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
 report['root_metadata']={key:value for key,value in cached.items() if key not in arrays}
 report['operator_configuration']=dict(period_steps=adapter.period_steps,phases=adapter.phases,conserved=list(adapter.state.conserved),tolerance=engine.tolerance)
else:
 row={'variance':1,'event':2}[stage]
 function=response.function(lambda values,z:values[row,ocean.heat_index]+values[row,ocean.amoc_index])
 direction=jnp.arange(1,4,dtype=point.dtype);direction/=jnp.linalg.norm(direction)
 value,gradient=function.value_and_grad(point)
 _,tangent=function.jvp(point,direction)
 checks.close('statistical forward/reverse derivative',tangent,jnp.vdot(gradient,direction))
 checks.require('finite statistical gradient',np.isfinite(gradient).all(),np.asarray(gradient).tolist())
 checks.metrics.update(value=float(value),gradient=np.asarray(gradient).tolist(),directional_derivative=float(tangent),direction=np.asarray(direction).tolist())
 report['scope']='Native periodic variance/event products at three mean-forcing controls. Independent full-statistic forward differences are a separate stage.'
report['status']='passed' if all(c['passed'] for c in checks.items) else 'failed';save()
