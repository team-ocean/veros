from pathlib import Path
import time,hashlib
from benchmarks.ad_demos.baseline import configure
configure()
import jax,jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
config=dict(setup='adjusted_basin',physics='fixed',mode='study',steps=None,spinup_steps=0,neutral_policy='nonstable',ram_checkpoints=4,disk_checkpoints=0)
root=Path('benchmarks/results/optimization-m2/periodic-precision');root.mkdir(parents=True,exist_ok=True);path=root/'precision.json';start=time.perf_counter()
report=dict(status='running',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=str(root/'probe.py'),probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),roots=[],checks=[])
def save():
 report['seconds']=time.perf_counter()-start;write_result(path,report)
save();ocean=ResearchOcean(config,CASES['sensitivity_seasonal']);response=Response(ocean,(2,3,4,5,6,7),config);point=jnp.zeros(6);direction=jnp.arange(1,7,dtype=point.dtype);direction/=jnp.linalg.norm(direction)
def values(z,tolerance):
 carry,p=ocean.controls(response.full(z));return ocean.prepared.periodic_response(carry,parameters=p,observe=ocean.observe,period_steps=response.period_steps,phases=tuple(m/12 for m in range(12)),tolerance=tolerance,max_cycles=32,diagnostics=False)['observations']
def objective(z,tolerance):
 v=values(z,tolerance);return jnp.mean(v[:,ocean.heat_index]+v[:,ocean.amoc_index])
for tolerance in (1e-9,3e-10):
 value,tangent=jax.jvp(lambda z:objective(z,tolerance),(point,),(direction,))
 # Retain Newton residuals and the largest unresolved coordinate independently.
 mapping,engine=next((m,e) for key,(m,e) in ocean.prepared._adjusted_responses.items() if key[1]==tolerance)
 solved=next(iter(engine.cache.values()));res=solved['state']-np.asarray(engine.mapping(solved['state'],solved['inputs']))
 row=dict(tolerance=tolerance,value=float(value),jvp=float(tangent),residual=solved['residual'],converged=solved['converged'],iterations=solved['iterations'],residual_history=solved['residual_history'],largest_residual_index=int(np.argmax(np.abs(res))),largest_residual_value=float(res[np.argmax(np.abs(res))]),finite_differences=[])
 report['roots'].append(row);save();print('Root',tolerance,row['residual'],row['iterations'],row['jvp'],flush=True)
 if tolerance==1e-9:
  gradient=jax.grad(lambda z:objective(z,tolerance))(point);row['vjp_contraction']=float(gradient@direction)
  report['checks'].append(dict(name='periodic tangent/adjoint agreement',passed=bool(np.isclose(row['jvp'],row['vjp_contraction'],rtol=2e-5,atol=1e-8))))
  for epsilon in (.01,.003,.001,.0003,.0001):
   plus=float(objective(point+epsilon*direction,tolerance));minus=float(objective(point-epsilon*direction,tolerance));fd=(plus-minus)/(2*epsilon)
   row['finite_differences'].append(dict(epsilon=epsilon,plus=plus,minus=minus,derivative=fd,passed=bool(np.isclose(fd,row['jvp'],rtol=2e-3,atol=1e-8))));save();print('FD',epsilon,fd,flush=True)
  report['checks'].append(dict(name='periodic finite-difference plateau',passed=sum(r['passed'] for r in row['finite_differences'])>=2))
a,b=report['roots'];report['checks'].extend([dict(name='tighter root preserves objective',passed=bool(np.isclose(a['value'],b['value'],rtol=1e-8,atol=1e-8))),dict(name='tighter root preserves derivative',passed=bool(np.isclose(a['jvp'],b['jvp'],rtol=2e-3,atol=1e-8)))])
report['status']='passed' if all(c['passed'] for c in report['checks']) else 'failed';save()
