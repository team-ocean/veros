from pathlib import Path
import hashlib,json,time
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.research import control_indices
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
root=Path('benchmarks/results/optimization-continuation');path=root/'observation-radius-fine.json'
config=dict(setup='global_4deg',physics='default',mode='study',steps=360,spinup_steps=0,neutral_policy='nonstable',ram_checkpoints=16,disk_checkpoints=0,device='cpu')
start=time.perf_counter();report=dict(status='running',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),measurements=[])
def save():
 report['seconds']=time.perf_counter()-start;write_result(path,report)
save();case=CASES['observation_trajectory'];ocean=ResearchOcean(config,case)
snapshot=Path('benchmarks/results/optimization-m1/derivative-path/native-prepared-initial.npz')
with np.load(snapshot) as data:
 fields=set(data.files)-{'failure_code','failed_iteration'};assert set(ocean.initial.variables.fields())==fields
 ocean.initial=ocean.prepared.replace_variables(ocean.initial,**{n:jnp.asarray(data[n]) for n in fields})._replace(failure_code=jnp.asarray(data['failure_code']),failed_iteration=jnp.asarray(data['failed_iteration']))
report['prepared_snapshot']=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
response=Response(ocean,control_indices(case),config)
point=jnp.zeros(response.indices.size);direction=jnp.arange(1,point.size+1,dtype=point.dtype)
candidates=response.function(lambda values,z:values[...,:4*ocean.nz].reshape(-1))
earlier=json.loads((root/'observation-radius.json').read_text());values,tangent=np.asarray(earlier['baseline']),np.asarray(earlier['tangent']);report['parent_report']=dict(path=str(root/'observation-radius.json'),sha256=hashlib.sha256((root/'observation-radius.json').read_bytes()).hexdigest())
report['baseline']=values.tolist();report['direction']=np.asarray(direction).tolist();report['tangent']=tangent.tolist();save()
for epsilon in (1e-6,1e-7):
 actual=np.asarray(candidates(point+epsilon*direction))-values;expected=epsilon*tangent;error=abs(actual-expected);tolerance=1e-5+1e-2*abs(expected)
 report['measurements'].append(dict(epsilon=epsilon,passed=bool(np.all(error<=tolerance)),failed_components=int(np.sum(error>tolerance)),maximum_tolerance_ratio=float(np.max(error/tolerance)),relative_vector_error=float(np.linalg.norm(error)/np.linalg.norm(expected)),actual=actual.tolist(),expected=expected.tolist()))
 save();print(epsilon,report['measurements'][-1]['failed_components'],report['measurements'][-1]['maximum_tolerance_ratio'],flush=True)
report['status']='measured';report['scope']='Finite-update scale investigation; the original 1e-3 criterion remains unchanged. No posterior ensemble rerun.';save()
