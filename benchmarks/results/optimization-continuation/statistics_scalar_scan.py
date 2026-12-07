"""Full-budget scalar climate loop parity and cost without ensemble batching."""
from pathlib import Path
import hashlib,time,json,traceback
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax,jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.common import Checks
path=Path(__file__).parent/'statistics-scalar-scan.json';assert not path.exists();started=time.perf_counter()
config=dict(setup='adjusted_basin',physics='fixed',mode='study',steps=None,spinup_steps=0,neutral_policy='nonstable')
report=dict(status='running',config=config,provenance=collect(config,source_directory=path.parent/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());checks=Checks()
def save():report.update(seconds=time.perf_counter()-started,checks=checks.items,metrics=checks.metrics);write_result(path,report)
checks.on_update=save;save()
try:
 ocean=ResearchOcean(config,CASES['observation_statistics']);response=Response(ocean,(2,4,6,8,9),config)
 response.thresholds=jnp.asarray(json.loads((path.parent/'statistics-sensitivity/result.json').read_text())['metrics']['climate_event_thresholds'])
 point=jnp.asarray([.01,-.005,.015,-.01,.02]);seed=71;doubled=True
 advance=jax.jit(lambda c,p,n:jax.lax.fori_loop(0,n,lambda i,x:ocean.prepared.step(x,parameters=p)[0],c))
 last=[None]
 def record(c,p,n):last[0]=advance(c,p,n);return last[0]
 response.statistical_advance=record
 rng=np.random.default_rng(seed);full=response.full(point).at[0].add(float(rng.uniform(-.3,.3)));phase=float(rng.uniform(0,360))
 def climate(full,phase,thresholds):
  carry,parameters=ocean.controls(full,phase_days=phase)
  carry=jax.lax.fori_loop(0,response.burnin_steps,lambda i,x:ocean.prepared.step(x,parameters=parameters)[0],carry)
  def sample(c,_):
   c=jax.lax.fori_loop(0,response.window_steps//12,lambda i,x:ocean.prepared.step(x,parameters=parameters)[0],c)
   return c,ocean.observe(c)
  final,samples=jax.lax.scan(sample,carry,None,length=12*response.windows*2)
  mean=jnp.mean(samples,axis=0)
  return final,jnp.stack((mean,jnp.var(samples,axis=0),jnp.mean(jax.nn.sigmoid(samples-thresholds),axis=0)))
 compiled=jax.jit(climate)
 begin=time.perf_counter();original=jax.block_until_ready(response.forward_statistics(point,seed=seed,doubled=doubled));report['host_first_seconds']=time.perf_counter()-begin;original_carry=last[0];save()
 begin=time.perf_counter();final,statistics=jax.block_until_ready(compiled(full,phase,response.thresholds));report['compiled_first_seconds']=time.perf_counter()-begin;save()
 checks.close('full-budget mean variance and events',statistics,original,rtol=1e-8,atol=1e-10)
 failures={};field_errors={};arrays={}
 for name,value in final.variables.items():
  target=np.asarray(getattr(original_carry.variables,name));value=np.asarray(value)
  if np.issubdtype(value.dtype,np.inexact):
   error=float(np.max(abs(value-target)));field_errors[name]=dict(max_error=error,reference_scale=float(np.max(abs(target))))
   if not np.allclose(value,target,rtol=1e-8,atol=1e-10):failures[name]=field_errors[name]
  elif not np.array_equal(value,target):failures[name]='different discrete state'
  arrays['host_'+name]=target;arrays['compiled_'+name]=value
 snapshot=path.with_suffix('.npz');np.savez_compressed(snapshot,**arrays)
 report['endpoints']=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest());report['field_errors']=field_errors;save()
 checks.require('full-budget native endpoint parity',not failures,failures)
 ocean.prepared.check_status(final)
 begin=time.perf_counter();jax.block_until_ready(response.forward_statistics(point,seed=seed,doubled=doubled));report['host_repeat_seconds']=time.perf_counter()-begin
 begin=time.perf_counter();jax.block_until_ready(compiled(full,phase,response.thresholds));report['compiled_repeat_seconds']=time.perf_counter()-begin
 report['steady_speedup']=report['host_repeat_seconds']/report['compiled_repeat_seconds'];report['status']='passed' if all(c['passed'] for c in checks.items) else 'failed'
except Exception as e:report.update(status='error',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['scope']='One scalar ordinary climate with identical forcing/mixing, random seed, phase, 20-year burn-in, 32 annual windows and monthly samples; complete endpoint and moment parity. Two CPU cores. No sampled state batching.';save()
