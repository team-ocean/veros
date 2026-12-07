"""Compare ordinary batched and independent native climate trajectories."""
from pathlib import Path
import hashlib,time,traceback,json
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax,jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.common import Checks
path=Path(__file__).parent/'ensemble-batch-benchmark.json';assert not path.exists();started=time.perf_counter()
config=dict(setup='adjusted_basin',physics='fixed',mode='study',steps=None,spinup_steps=0,neutral_policy='nonstable')
report=dict(status='running',config=config,provenance=collect(config,source_directory=path.parent/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());checks=Checks()
def save():report.update(seconds=time.perf_counter()-started,checks=checks.items,metrics=checks.metrics);write_result(path,report)
checks.on_update=save;save()
try:
 ocean=ResearchOcean(config,CASES['observation_statistics'])
 thresholds=jnp.asarray(json.loads((path.parent/'statistics-sensitivity/result.json').read_text())['metrics']['climate_event_thresholds'])
 controls=jnp.zeros((4,16)).at[:,2].set(jnp.array([-.03,-.01,.01,.03])).at[:,8].set(jnp.array([-.01,.02,-.03,.01]))
 phases=jnp.asarray([float(np.random.default_rng(i).uniform(0,360)) for i in range(4)])
 def climate(full,phase):
  carry,parameters=ocean.controls(full,phase_days=phase)
  def sample(c,_):
   c=jax.lax.fori_loop(0,120,lambda i,x:ocean.prepared.step(x,parameters=parameters)[0],c)
   return c,ocean.observe(c)
  final,samples=jax.lax.scan(sample,carry,None,length=12)
  mean=jnp.mean(samples,axis=0)
  return final,jnp.stack((mean,jnp.var(samples,axis=0),jnp.mean(jax.nn.sigmoid(samples-thresholds),axis=0)))
 single=jax.jit(climate);batch=jax.jit(jax.vmap(climate))
 begin=time.perf_counter();scalar=[jax.block_until_ready(single(z,p)) for z,p in zip(controls,phases)];report['serial_compile_and_first_four_seconds']=time.perf_counter()-begin;save()
 begin=time.perf_counter();batched=jax.block_until_ready(batch(controls,phases));report['batch_compile_and_first_four_seconds']=time.perf_counter()-begin;save()
 expected=jnp.stack([item[1] for item in scalar]);checks.close('all native moment arrays',batched[1],expected,rtol=1e-8,atol=1e-10)
 failures={};maximum=0.
 for name,value in batched[0].variables.items():
  target=np.stack([np.asarray(getattr(item[0].variables,name)) for item in scalar]);value=np.asarray(value)
  if np.issubdtype(value.dtype,np.inexact):
   error=float(np.max(abs(value-target)));maximum=max(maximum,error)
   if not np.allclose(value,target,rtol=1e-8,atol=1e-10):failures[name]=error
  elif not np.array_equal(value,target):failures[name]='different discrete state'
 checks.require('complete native endpoint fields',not failures,dict(max_absolute_error=maximum,failures=failures))
 checks.require('all integration statuses',np.all(np.asarray(batched[0].failure_code)==0),np.asarray(batched[0].failure_code).tolist())
 timings=[]
 for _ in range(2):
  begin=time.perf_counter();[jax.block_until_ready(single(z,p)) for z,p in zip(controls,phases)];serial=time.perf_counter()-begin
  begin=time.perf_counter();jax.block_until_ready(batch(controls,phases));parallel=time.perf_counter()-begin
  timings.append(dict(serial_four_seconds=serial,batch_four_seconds=parallel,speedup=serial/parallel))
 report['steady_timings']=timings
 report['status']='passed' if all(c['passed'] for c in checks.items) else 'failed'
except Exception as e:report.update(status='error',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['scope']='Four ordinary one-year native trajectories with distinct forcing/mixing controls and phases, monthly samples, complete endpoint comparisons, and two repeated timing pairs on two CPU cores. This pilot does not replace full climate adjustment budgets.';save()
