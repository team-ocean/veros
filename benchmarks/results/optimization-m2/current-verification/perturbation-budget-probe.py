from pathlib import Path
import time,hashlib
from benchmarks.ad_demos.baseline import configure
configure()
import jax.numpy as jnp,numpy as np
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.research import mean_feature
from benchmarks.ad_demos.inverse import constrained_minimum
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
config=dict(setup='adjusted_basin',physics='fixed',mode='study',steps=None,spinup_steps=0,neutral_policy='nonstable',ram_checkpoints=64,device='cpu')
root=Path('benchmarks/results/optimization-m2/current-verification');path=root/'perturbation-equilibrium-budget-audit.json';start=time.perf_counter();checks=Checks()
report=dict(status='running',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=str(root/'perturbation-budget-probe.py'),probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
def save():
 report.update(seconds=time.perf_counter()-start,checks=checks.items,metrics=checks.metrics);write_result(path,report)
checks.on_update=save;save()
ocean=ResearchOcean(config,CASES['perturbation_equilibrium']);response=Response(ocean,(2,6),config);point=jnp.zeros(2)
baseline=float(mean_feature(response.values(point),ocean.amoc_index,response.kind));target=.9*baseline
constraint=response.function(lambda values,z:target-mean_feature(values,ocean.amoc_index,response.kind))
fit,diagnostic=constrained_minimum(constraint,point,radius=3)
checks.metrics.update(scope='Supporting expanded-control-budget experiment; the matrix case retains its unit-radius budget.',baseline_sv=baseline,target_sv=target,expanded_radius=3,controls=np.asarray(fit).tolist(),optimization=diagnostic)
checks.require('expanded budget reaches the target',diagnostic['success'] and diagnostic['feasible'],diagnostic)
checks.require('expanded budget minimum-cost stationarity',diagnostic['stationarity_residual']<1e-3,diagnostic['stationarity_residual'])
checks.require('expanded budget complementarity',np.max(np.abs(diagnostic['complementarity']))<1e-3,diagnostic['complementarity'])
checks.require('expanded solution requires more than unit radius',float(jnp.linalg.norm(fit))>1+1e-5,float(jnp.linalg.norm(fit)))
ocean.check_controls(response.full(fit),checks)
response.validate(fit,checks)
response.audit(constraint,fit,checks)
report['status']='passed' if all(c['passed'] for c in checks.items) else 'failed';save();print(report['status'],diagnostic,flush=True)
