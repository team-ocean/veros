"""Complete the public GPU transpose after verified native tangent products."""
from pathlib import Path
import faulthandler
import ast
import zipfile
import hashlib
import json
import os
import sys
import time
import traceback
os.environ.update(JAX_PLATFORMS="cuda,cpu",XLA_PYTHON_CLIENT_PREALLOCATE="false",JAX_COMPILATION_CACHE_DIR=str(Path('.cache/optimization-debug/resume/jax-gpu').resolve()))
from benchmarks.ad_demos.baseline import configure
configure('gpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.geometry_reference import evaluate
from benchmarks.ad_demos.geometry_response import FiniteGeometryError
sys.path.insert(0,str(Path('test').resolve()))
from geometry_reference_initial_test import owner
root=Path(__file__).parent
output=root/'gpu-geometry-transpose-current.json'
assert not output.exists()
started=time.perf_counter()
parent=root/'gpu-geometry-derivative-profile.json'
prior=json.loads(parent.read_text())
assert any(event['stage']=='direct_vjp_complete' for event in prior['events'])
assert any(event['stage']=='wrapped_jvp_complete' for event in prior['events'])
report=dict(status='running',phase='setup',producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),parent=dict(path=str(parent.resolve()),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),events=[],provenance=collect(dict(setup='acc',device='gpu'),source_directory=root/'gpu-geometry-transpose-current-sources'),scope='Prepared public GPU geometry scalar transpose, two finite differences and JIT. Reuse only the independently measured native contraction after matching the canonical value and numerical source. No global GPU case or memory-fit claim.')
unused = {'veros/statistics.py', 'benchmarks/ad_demos/statistical_reference.py', 'benchmarks/ad_demos/tracer_reference.py'}
for name in prior['provenance']['source_sha256']:
 if name in unused:
  continue
 if name == 'veros/integration.py':
  with zipfile.ZipFile(prior['provenance']['source_snapshot']) as archive:
   old = ast.parse(archive.read(name))
  new = ast.parse(Path(name).read_text())
  for module in (old,new):
   cls=next(node for node in module.body if isinstance(node,ast.ClassDef) and node.name=='PreparedIntegrator')
   cls.body=[node for node in cls.body if not (isinstance(node,ast.FunctionDef) and node.name=='statistical_response')]
  assert ast.dump(old,include_attributes=False)==ast.dump(new,include_attributes=False)
  continue
 assert report['provenance']['source_sha256'][name]==prior['provenance']['source_sha256'][name],name
report['source_compatibility']=dict(native_model_and_reference=True,unused_statistical_api_changes=True)
for name in ['geometry_reference_initial_test.py','bathymetry_helpers.py']:
 path=Path('test')/name
 target=root/('gpu-geometry-transpose-current-'+name)
 assert not target.exists()
 target.write_bytes(path.read_bytes())
 report.setdefault('fixture_sources',{})[name]=dict(path=str(target.resolve()),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
def mark(stage):
 report.update(phase=stage,seconds=time.perf_counter()-started)
 report['events'].append(dict(stage=stage,seconds=report['seconds']))
 write_result(output,report)
original_init=FiniteGeometryError.__init__
def measured_init(self,*args,**kwargs):
 original_init(self,*args,**kwargs)
 self.progress=mark
FiniteGeometryError.__init__=measured_init
faulthandler.dump_traceback_later(60,repeat=True)
mark('setup')
try:
 ocean=owner()
 ocean.sim.build_grid_reference=lambda carry,**kwargs:evaluate(ocean,carry,**kwargs)
 report['settings']=dict(ocean.sim.state.settings.items())
 def objective(z):
  carry=ocean.prepared.with_vertical_grid(ocean.initial,widths=ocean.initial.variables.dzt+z*jnp.asarray([4.,-2.,-3.,1.]))
  return ocean.prepared.grid_reference_error(carry,refinement=2,response='trajectory',steps=2)['error']
 point=jnp.asarray(0.3)
 mark('ordinary_primal')
 value=float(objective(point))
 np.testing.assert_allclose(value,prior['ordinary'][0],rtol=1e-12,atol=1e-12)
 report['canonical_value']=value
 mark('public_transpose')
 gradient=float(jax.grad(objective)(point))
 np.testing.assert_allclose(gradient,prior['native_gradient_contraction'],rtol=1e-7,atol=1e-10)
 report['gradient']=gradient
 mark('public_transpose_complete')
 for epsilon in (1e-3,1e-4):
  difference=float((objective(point+epsilon)-objective(point-epsilon))/(2*epsilon))
  np.testing.assert_allclose(gradient,difference,rtol=2e-3,atol=1e-8)
  report.setdefault('finite_differences',[]).append(dict(epsilon=epsilon,derivative=difference))
  mark('finite_difference_complete')
 np.testing.assert_allclose(float(jax.jit(objective)(point)),value,rtol=1e-12,atol=1e-12)
 engine=next(iter(ocean._geometry_errors.values()))
 assert len(engine.statistics)==2 and all(s['replay_relative_error']<1e-10 for s in engine.statistics)
 assert not any(name in sys.modules for name in ['veros.statistics','benchmarks.ad_demos.statistical_reference','benchmarks.ad_demos.tracer_reference'])
 report.update(status='passed',checkpoint_statistics=engine.statistics)
 mark('complete')
except Exception as error:
 report.update(status='error',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
 mark('error')
 raise
finally:
 faulthandler.cancel_dump_traceback_later()
