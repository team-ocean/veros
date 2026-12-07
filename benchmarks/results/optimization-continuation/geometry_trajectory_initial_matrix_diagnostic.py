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
directory=root/'geometry-trajectory-matrix-diagnostic'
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
report=dict(status='running',phase='setup',demo='geometry_trajectory',config=config,producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),parent=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),retained_prefix_count=7,provenance=collect(config,source_directory=directory/'sources'),completed_case=False,checkpoint_events=[],scope='Original initial trajectory residual and grouped Jacobian, independent streamed direction, native adjoint-gradient comparison and constrained quadratic model diagnostics. Test ordinary losses at diagnostic candidate controls; no optimization success or complete case acceptance is claimed.')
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
  if isinstance(node,ast.Assign) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='audit':break
 return ast.dump(ast.Module(body=body,type_ignores=[]),include_attributes=False)
assert initial_program(old_research)==initial_program(new_research)
for name in ['JaxResidual','project']:
 assert ast.dump(named(old_inverse,name),include_attributes=False)==ast.dump(named(new_inverse,name),include_attributes=False)
def model_program(module):
 return next(node for node in ast.walk(named(module,'least_squares')) if isinstance(node,ast.If) and 'np.linalg.norm(point + step)' in ast.unparse(node.test))
assert ast.dump(model_program(old_inverse),include_attributes=False)==ast.dump(model_program(new_inverse),include_attributes=False)
report['source_compatibility']=dict(initial_objective=True,native_residual_protocol=True,constrained_local_model=True)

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
class DiagnosticComplete(Exception):
 pass

def diagnose(residual,point,**kwargs):
 import numpy as np
 from scipy.optimize import minimize, brentq
 from benchmarks.ad_demos.inverse import project
 assert kwargs['prior_precision']==0 and kwargs['radius']==1
 p=np.asarray(point)
 radius=1.0
 report['phase']='grouped_jacobian';save()
 r=np.asarray(residual(point)).reshape(-1)
 matrix=np.asarray(residual.jacobian(point))
 gradient=matrix.T@r
 hessian=matrix.T@matrix
 native=np.asarray(next(check['detail'] for check in prior['checks'] if check['name']=='finite gradient'))
 direction=np.arange(1,point.size+1,dtype=float);direction/=np.linalg.norm(direction)
 np.testing.assert_allclose(0.5*(r@r),prior['metrics']['gradient_audits'][0]['value'],rtol=1e-12,atol=1e-12)
 snapshot=directory/'initial-linear-model.npz'
 arrays=dict(matrix=matrix,residual=r,point=p,native_gradient=native,grouped_gradient=gradient,direction=direction)
 cells=dict(zip(residual.function.__code__.co_freevars,(cell.cell_contents for cell in residual.function.__closure__)))
 for name in ['target','scale','train_indices']:
  arrays[name]=np.asarray(cells[name])
 np.savez_compressed(snapshot,**arrays)
 report['model_snapshot']=dict(path=str(snapshot.resolve()),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
 report['matrix_shape']=list(matrix.shape)
 report['native_gradient']=native
 report['grouped_gradient']=gradient
 report['gradient_relative_error']=float(np.linalg.norm(gradient-native)/np.linalg.norm(native))
 report['gradient_matches_original_tolerance']=bool(np.allclose(gradient,native,rtol=1e-5,atol=1e-9))
 scaling=np.sqrt(np.maximum(np.diag(hessian),1e-12))
 step=np.linalg.lstsq(matrix/scaling,-r,rcond=1e-12)[0]/scaling
 result=minimize(lambda v:gradient@v+0.5*v@hessian@v,project(p+step,radius)-p,jac=lambda v:gradient+hessian@v,method='SLSQP',constraints=dict(type='ineq',fun=lambda v:radius**2-(p+v)@(p+v),jac=lambda v:-2*(p+v)),options=dict(maxiter=100,ftol=1e-12))
 old_point=p+result.x
 u,singular,vt=np.linalg.svd(matrix,full_matrices=False)
 coefficients=singular*(u.T@(matrix@p-r))
 divisor=max(float(singular[0]**2),float(np.max(abs(coefficients))),1e-30)
 diagonal=singular**2/divisor
 rhs=coefficients/divisor
 def candidate(multiplier):
  denominator=diagonal+multiplier
  return vt.T@np.divide(rhs,denominator,out=np.zeros_like(rhs),where=denominator>0)
 optimum=candidate(0)
 multiplier=0.0
 if np.linalg.norm(optimum)>radius:
  upper=1.0
  while np.linalg.norm(candidate(upper))>radius:upper*=2
  multiplier=brentq(lambda value:np.linalg.norm(candidate(value))-radius,0,upper,xtol=np.finfo(float).tiny,rtol=8*np.finfo(float).eps,maxiter=500)
  optimum=candidate(multiplier)
 multiplier*=divisor
 def model_loss(z):
  vector=r+matrix@(z-p)
  return float(0.5*vector@vector)
 def stationarity(z,multiplier):
  return float(np.linalg.norm(matrix.T@(r+matrix@(z-p))+multiplier*z)/max(np.linalg.norm(gradient),1e-30))
 estimated=max(0.0,float(-old_point@(gradient+hessian@(old_point-p))/max(old_point@old_point,1e-30))) if np.linalg.norm(old_point)>radius-1e-6 else 0.0
 report['local_quadratic_model']=dict(singular_values=singular,slsqp=dict(point=old_point,success=bool(result.success),message=str(result.message),iterations=int(result.nit),predicted_loss=model_loss(old_point),relative_stationarity=stationarity(old_point,estimated)),spectral_solution=dict(point=optimum,multiplier=multiplier,predicted_loss=model_loss(optimum),relative_stationarity=stationarity(optimum,multiplier),norm=float(np.linalg.norm(optimum))))
 report['phase']='independent_streamed_direction';save()
 value,tangent=residual.jvp(point,jnp.asarray(direction))
 value,tangent=np.asarray(value).reshape(-1),np.asarray(tangent).reshape(-1)
 grouped=matrix@direction
 report['directional_vector_relative_error']=float(np.linalg.norm(grouped-tangent)/max(np.linalg.norm(tangent),1e-30))
 report['directional_vectors_match']=bool(np.allclose(grouped,tangent,rtol=1e-5,atol=1e-9))
 report['streamed_primal_maximum_error']=float(np.max(abs(value-r)))
 target=directory/'independent-streamed-direction.npz';np.savez_compressed(target,direction=direction,grouped=grouped,streamed=tangent,primal=value)
 report['direction_snapshot']=dict(path=str(target.resolve()),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
 report['phase']='ordinary_candidate_checks';report['candidate_checks']=[];save()
 norm=max(np.linalg.norm(native),1e-30)
 choices=[('SLSQP',old_point),('spectral',optimum),*[(f'steepest_{alpha}',project(p-alpha*native/norm,radius)) for alpha in (0.1,0.3,1.0)],('synthetic_truth',np.linspace(0.15,0.4,point.size))]
 for label,z in choices:
  admissible=kwargs.get('admissible')
  valid=admissible is None or admissible(jnp.asarray(z))
  row=dict(label=label,point=z,admissible=valid,predicted_loss=model_loss(z))
  if valid:
   actual=np.asarray(residual(jnp.asarray(z))).reshape(-1)
   row['ordinary_loss']=float(0.5*actual@actual)
  report['candidate_checks'].append(row);save()
 report['diagnostic_complete']=True
 raise DiagnosticComplete()
research.multistart_least_squares=diagnose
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
except DiagnosticComplete:
 assert checks.items[:7]==prior['checks']
 report.update(status='measured',phase='diagnostic_complete')
except Exception as error:
 report.update(status='error',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
if 'response' in locals() and response.finite is not None:
 report['checkpoint_statistics']=response.finite.statistics
save()
print(dict(status=report['status'],checks=len(checks.items),seconds=report['seconds'],error=report.get('error')))
