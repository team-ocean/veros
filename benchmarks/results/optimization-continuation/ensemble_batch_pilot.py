"""Trace ordinary independent ensemble execution before budgeting a batch."""
from pathlib import Path
import hashlib,time,traceback
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax,jax.numpy as jnp
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
path=Path(__file__).parent/'ensemble-batch-pilot.json';assert not path.exists()
start=time.perf_counter();config=dict(setup='adjusted_basin',physics='fixed',mode='study',steps=None,spinup_steps=0,neutral_policy='nonstable')
report=dict(status='running',config=config,provenance=collect(config,source_directory=path.parent/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());write_result(path,report)
try:
 ocean=ResearchOcean(config,CASES['sensitivity_statistics'])
 def step(z):
  carry,parameters=ocean.controls(z)
  return ocean.prepared.step(carry,parameters=parameters)[0]
 shape=jax.eval_shape(jax.vmap(step),jnp.zeros((2,16)))
 report.update(status='passed',batched_temperature_shape=shape.variables.temp.shape)
except Exception as e:report.update(status='unsupported',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-start;write_result(path,report)
