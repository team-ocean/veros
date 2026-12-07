"""Verify fused observations over the original full independent-climate budget."""
from pathlib import Path
import hashlib,time,json
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax,jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.__main__ import write_result
path=Path(__file__).parent/'statistics-observe-full.json';assert not path.exists();start=time.perf_counter()
config=dict(setup='adjusted_basin',physics='fixed',mode='study',steps=None,spinup_steps=0,neutral_policy='nonstable')
report=dict(status='running',config=config,provenance=collect(config,source_directory=path.parent/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());checks=Checks()
def save():report.update(seconds=time.perf_counter()-start,checks=checks.items,metrics=checks.metrics);write_result(path,report)
checks.on_update=save;save()
parent=path.parent/'statistics-scalar-scan.json';prior=json.loads(parent.read_text());assert prior['status']=='passed'
keys=[k for k in prior['provenance']['source_sha256'] if k.startswith('veros/') or k in ('benchmarks/ad_demos/research_ocean.py','benchmarks/ad_demos/adjusted_basin.py','benchmarks/ad_demos/responses.py')]
assert all(prior['provenance']['source_sha256'][k]==report['provenance']['source_sha256'][k] for k in keys)
report['parent_report']=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
ocean=ResearchOcean(config,CASES['observation_statistics']);response=Response(ocean,(2,4,6,8,9),config)
response.thresholds=jnp.asarray(json.loads((path.parent/'statistics-sensitivity/result.json').read_text())['metrics']['climate_event_thresholds'])
ocean.observe=jax.jit(ocean.observe)
advance=jax.jit(lambda c,p,n:jax.lax.fori_loop(0,n,lambda i,x:ocean.prepared.step(x,parameters=p)[0],c));last=[None]
def record(c,p,n):last[0]=advance(c,p,n);return last[0]
response.statistical_advance=record
begin=time.perf_counter();values=jax.block_until_ready(response.forward_statistics(jnp.asarray([.01,-.005,.015,-.01,.02]),seed=71,doubled=True));report['full_climate_seconds']=time.perf_counter()-begin;save()
checks.close('full-budget fused mean variance and events',values,prior['checks'][0]['detail']['expected'],rtol=1e-10,atol=1e-10)
reference=prior['endpoints'];snapshot=Path(reference['path']);assert hashlib.sha256(snapshot.read_bytes()).hexdigest()==reference['sha256']
failures={}
with np.load(snapshot) as data:
 for name,value in last[0].variables.items():
  value=np.asarray(value);expected=data['host_'+name]
  if np.issubdtype(value.dtype,np.inexact):
   if not np.allclose(value,expected,rtol=1e-8,atol=1e-10):failures[name]=float(np.max(abs(value-expected)))
  elif not np.array_equal(value,expected):failures[name]='different discrete state'
checks.require('full-budget fused native endpoint parity',not failures,failures)
report['status']='passed' if all(c['passed'] for c in checks.items) else 'failed';report['scope']='Source-matched original scalar host trajectory, identical controls, seed, 20-year burn-in and 32 annual windows. Only observation evaluation is compiled. All moments and endpoint fields checked against preserved ordinary execution.';save()
