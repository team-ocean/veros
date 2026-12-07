from pathlib import Path
import sys,time,json,hashlib
from benchmarks.ad_demos.baseline import configure
configure("gpu")
import jax,jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.common import Checks,gradient_checks
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
steps=int(sys.argv[1])
config=dict(setup='global_4deg',physics='default',mode='acceptance',steps=steps,spinup_steps=360,neutral_policy='nonstable',ram_checkpoints=16,disk_checkpoints=0,device='gpu')
root=Path(sys.argv[2]) if len(sys.argv)>2 else Path('benchmarks/results/optimization-m1/gpu-forcing-audit')
root.mkdir(parents=True,exist_ok=True)
path=root/f'audit-{steps}.json'
checks=Checks()
report=dict(status='running',configuration=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=str(root/'probe.py'),probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
started=time.perf_counter()
def update():
 report.update(checks=checks.items,metrics=checks.metrics,seconds=time.perf_counter()-started)
 write_result(path,report)
checks.on_update=update
update()
ocean=ResearchOcean(dict(config,spinup_steps=0),CASES['perturbation_trajectory'])
snapshot=Path('benchmarks/results/optimization-m1/derivative-path/native-prepared-initial.npz')
with np.load(snapshot) as data:
 fields=set(data.files)-{'failure_code','failed_iteration'}
 assert set(ocean.initial.variables.fields())==fields
 initial=ocean.prepared.replace_variables(ocean.initial,**{n:jnp.asarray(data[n]) for n in fields})
 initial=initial._replace(failure_code=jnp.asarray(data['failure_code']),failed_iteration=jnp.asarray(data['failed_iteration']))
ocean.initial=initial
report['initial_snapshot']=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),preparation='Complete native CPU 360-day prepared carry restored for this GPU response audit.')
update()
response=Response(ocean,(2,3,6,7),config)
point=jnp.zeros(4)
function=response.function(lambda values,z:jnp.mean(values[...,ocean.heat_index]))
gradient_checks(function,point,checks)
checks.metrics['checkpoint_observation_discrepancies']=[s['checkpoint_observation_discrepancy'] for s in response.finite.statistics]
report['status']='passed' if all(c['passed'] for c in checks.items) else 'failed'
update()
print(report['status'],[(c['name'],c['passed']) for c in checks.items],flush=True)
