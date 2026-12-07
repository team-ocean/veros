"""Clear the declared trajectory's initial derivative gate before its inverse fit."""
from pathlib import Path
import hashlib
import time
import traceback
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import psutil
from benchmarks.ad_demos import research
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from veros.checkpointing import CheckpointedIntegrator
root=Path(__file__).parent
directory=root/'geometry-trajectory-initial-derivative-preflight'
assert not directory.exists()
directory.mkdir()
output=directory/'result.json'
started=time.perf_counter()
config=dict(setup='global_4deg',mode='study',physics='default',device='cpu',steps=None,spinup_steps=0,neutral_policy='nonstable',ram_checkpoints=4,disk_checkpoints=0,artifact_directory=str(directory))
report=dict(status='running',phase='setup',demo='geometry_trajectory',config=config,producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),provenance=collect(config,source_directory=directory/'sources'),checkpoint_events=[],completed_case=False,scope='Original 30-day global geometry inverse objective, initial control point, synthetic truth, physical controls and all initial derivative criteria. Stop before the first optimizer invocation. No inverse fit, refined grid optimization, held-out validation or complete case acceptance is claimed.')
process=psutil.Process()
def save():
 report.update(seconds=time.perf_counter()-started,rss_mib=process.memory_info().rss/2**20)
 write_result(output,report)
checks=Checks(on_update=save)
report.update(checks=checks.items,metrics=checks.metrics)
original=CheckpointedIntegrator.value_and_grad
def checkpoint(self,*args,**kwargs):
 event=dict(steps=kwargs.get('n_steps'),status='running',start=time.perf_counter()-started)
 report['checkpoint_events'].append(event)
 report['phase']='checkpoint_gradient'
 save()
 result=original(self,*args,**kwargs)
 jax.block_until_ready((result.gradient,result.parameter_gradient))
 event.update(status='complete',end=time.perf_counter()-started,statistics=result.statistics)
 report['phase']='checkpoint_complete'
 save()
 return result
CheckpointedIntegrator.value_and_grad=checkpoint
class InitialAuditComplete(Exception):
 pass
def stop_before_fit(*args,**kwargs):
 report['initial_derivative_gate_cleared']=True
 raise InitialAuditComplete()
research.multistart_least_squares=stop_before_fit
save()
try:
 case=CASES['geometry_trajectory']
 ocean=research.ResearchOcean(config,case)
 response=research.Response(ocean,research.control_indices(case),config)
 report['native_model_settings']=dict(ocean.sim.state.settings.items())
 report['declared_steps']=response.steps
 report['horizon_days']=response.steps*ocean.dt/86400
 assert report['horizon_days']==30
 response.validate(jnp.zeros(4),checks)
 research.fit_controls(response,checks,geometry=True)
 raise RuntimeError('The inverse fitter unexpectedly returned')
except InitialAuditComplete:
 assert checks.items and all(check['passed'] for check in checks.items)
 report.update(status='passed',phase='initial_audit_complete')
except Exception as error:
 report.update(status='error',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
if 'response' in locals() and response.finite is not None:
 report['checkpoint_statistics']=response.finite.statistics
save()
print(dict(status=report['status'],checks=len(checks.items),seconds=report['seconds'],error=report.get('error')))
