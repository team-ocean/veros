"""Run the trajectory inverse after its verified initial derivative audit."""
from pathlib import Path
import copy
import ast
import hashlib
import json
import shutil
import sys
import time
import traceback
import zipfile
root=Path(__file__).resolve().parent
parent=root/'geometry-trajectory-initial-derivative-preflight/result.json'
prior=json.loads(parent.read_text())
assert prior['status']=='passed' and prior['initial_derivative_gate_cleared']
assert len(prior['checks'])==7 and all(check['passed'] for check in prior['checks'])
directory=root/'geometry-trajectory-gradient-start-resume'
assert not directory.exists()
directory.mkdir()
physics=directory/'physics'
with zipfile.ZipFile(prior['provenance']['source_snapshot']) as archive:
 for name,digest in prior['provenance']['source_sha256'].items():
  if not name.startswith('veros/'):
   continue
  contents=archive.read(name)
  assert hashlib.sha256(contents).hexdigest()==digest
  target=physics/name
  target.parent.mkdir(parents=True,exist_ok=True)
  target.write_bytes(contents)
for name,digest in prior['provenance']['native_extensions'].items():
 contents=Path(name).read_bytes()
 assert hashlib.sha256(contents).hexdigest()==digest
 (physics/name).write_bytes(contents)
shutil.copyfile('veros/setups/global_4deg/assets.json',physics/'veros/setups/global_4deg/assets.json')
sys.path.insert(0,str(physics))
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
started=time.perf_counter()
config=dict(prior['config'],artifact_directory=str(directory))
output=directory/'result.json'
report=dict(status='running',phase='setup',demo='geometry_trajectory',config=config,producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),parent=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),retained_prefix_count=7,provenance=collect(config,source_directory=directory/'sources'),completed_case=False,checkpoint_events=[],scope='Exact verified seven-check initial prefix, fresh matching initial objective and trajectory inverse with bounded gradient initialization. Retain all optimizer, withheld-response, identifiability and control criteria. Stop before refined-grid validation; no complete geometry case is claimed.')
for name,digest in prior['provenance']['source_sha256'].items():
 if name.startswith('veros/') or name in ('benchmarks/ad_demos/responses.py','benchmarks/ad_demos/research_ocean.py','benchmarks/ad_demos/finite_response.py','benchmarks/ad_demos/common.py','benchmarks/ad_demos/geometry_setup.py'):
  assert report['provenance']['source_sha256'][name]==digest,name
with zipfile.ZipFile(prior['provenance']['source_snapshot']) as archive:
 old_research=ast.parse(archive.read('benchmarks/ad_demos/research.py'))
 old_inverse=ast.parse(archive.read('benchmarks/ad_demos/inverse.py'))
new_research=ast.parse(Path('benchmarks/ad_demos/research.py').read_text())
new_inverse=ast.parse(Path('benchmarks/ad_demos/inverse.py').read_text())
def named(module,name):
 return next(node for node in module.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name==name)
def initial_program(module):
 body=[]
 for node in named(module,'fit_controls').body:
  body.append(node)
  if isinstance(node,ast.Assign) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='audit':
   assert isinstance(node.targets[0],ast.Tuple) and len(node.targets[0].elts)==2
   assert node.targets[0].elts[1].id in ('_','initial_gradient')
   node.targets[0].elts[1].id='_'
   break
 return ast.dump(ast.Module(body=body,type_ignores=[]),include_attributes=False)
assert initial_program(old_research)==initial_program(new_research)
for name in ['JaxResidual','project']:
 assert ast.dump(named(old_inverse,name),include_attributes=False)==ast.dump(named(new_inverse,name),include_attributes=False)
verification_path=root/'inverse-gradient-start-verified.json'
verification=json.loads(verification_path.read_text())
assert verification['status']=='passed' and verification['pytest_exit_code']==0
for name in ['benchmarks/ad_demos/inverse.py','benchmarks/ad_demos/research.py']:
 assert report['provenance']['source_sha256'][name]==verification['provenance']['source_sha256'][name]
report['initialization_verification']=dict(path=str(verification_path.resolve()),sha256=hashlib.sha256(verification_path.read_bytes()).hexdigest())
diagnostic_path=root/'geometry-trajectory-matrix-diagnostic/result.json'
diagnostic=json.loads(diagnostic_path.read_text())
assert diagnostic['status']=='measured' and diagnostic['gradient_matches_original_tolerance'] and diagnostic['directional_vectors_match']
report['initial_model_diagnostic']=dict(path=str(diagnostic_path.resolve()),sha256=hashlib.sha256(diagnostic_path.read_bytes()).hexdigest())
report['source_compatibility']=dict(initial_objective_and_audit=True,native_residual_protocol=True)
report['algorithm_change']='Bounded gradient initialization from the independently checked original initial gradient; reject inadmissible native geometry trials. The objective, control norm, scientific gates and convergence tolerances are unchanged.'

checks=Checks()
checks.items=copy.deepcopy(prior['checks'])
checks.metrics=copy.deepcopy(prior['metrics'])
report.update(checks=checks.items,metrics=checks.metrics)
process=psutil.Process()
def save():
 report.update(seconds=time.perf_counter()-started,rss_mib=process.memory_info().rss/2**20)
 write_result(output,report)
checks.on_update=save
original_checkpoint=CheckpointedIntegrator.value_and_grad
def checkpoint(self,*args,**kwargs):
 event=dict(steps=kwargs.get('n_steps'),status='running',start=time.perf_counter()-started)
 report['checkpoint_events'].append(event)
 report['phase']='checkpoint_gradient';save()
 result=original_checkpoint(self,*args,**kwargs)
 jax.block_until_ready((result.gradient,result.parameter_gradient))
 event.update(status='complete',end=time.perf_counter()-started,statistics=result.statistics)
 report['phase']='checkpoint_complete';save()
 return result
CheckpointedIntegrator.value_and_grad=checkpoint
class InverseComplete(Exception):
 pass
def stop_before_refinement(response,fit,checks):
 report.update(inverse_stage_complete=True,fitted=fit.tolist())
 raise InverseComplete()
research.geometry_validation=stop_before_refinement
save()
try:
 case=CASES['geometry_trajectory']
 ocean=research.ResearchOcean(config,case)
 assert dict(ocean.sim.state.settings.items())==prior['native_model_settings']
 response=research.Response(ocean,research.control_indices(case),config)
 assert response.steps*ocean.dt/86400==30
 original_audit=response.audit
 audit=prior['metrics']['gradient_audits'][0]
 gradient=next(check['detail'] for check in prior['checks'] if check['name']=='finite gradient')
 def initial_audit(function,point,checks,*args,**kwargs):
  assert point.tolist()==audit['point']
  value=float(function(point))
  assert abs(value-audit['value'])<1e-12
  report['retained_audit_canonical']=value
  response.audit=original_audit
  save()
  return value,jnp.asarray(gradient)
 response.audit=initial_audit
 research.fit_controls(response,checks,geometry=True)
 raise RuntimeError('The inverse stage unexpectedly returned')
except InverseComplete:
 assert checks.items[:7]==prior['checks']
 report.update(status='passed' if all(check['passed'] for check in checks.items) else 'failed',phase='inverse_complete')
except Exception as error:
 report.update(status='error',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
if 'response' in locals() and response.finite is not None:
 report['checkpoint_statistics']=response.finite.statistics
save()
print(dict(status=report['status'],checks=len(checks.items),seconds=report['seconds'],error=report.get('error')))
