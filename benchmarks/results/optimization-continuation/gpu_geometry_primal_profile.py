"""Separate ordinary GPU reference work from its enclosing host callback."""
from pathlib import Path
import faulthandler
import hashlib
import os
import sys
import time
import traceback
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_COMPILATION_CACHE_DIR=str(Path('.cache/optimization-debug/resume/jax-gpu').resolve()))
from benchmarks.ad_demos.baseline import configure
configure('gpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.geometry_response import FiniteGeometryError
from benchmarks.ad_demos.geometry_reference import RefinedGeometry
sys.path.insert(0,str(Path('test').resolve()))
from geometry_reference_initial_test import owner
root=Path(__file__).parent
output=root/'gpu-geometry-primal-profile.json'
assert not output.exists()
started=time.perf_counter()
report=dict(status='running',phase='setup',producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), events=[],provenance=collect(dict(setup='acc',device='gpu'),source_directory=root/'gpu-geometry-primal-profile-sources'))
def mark(stage):
 report.update(phase=stage,seconds=time.perf_counter()-started)
 report['events'].append(dict(stage=stage,seconds=report['seconds']))
 write_result(output,report)
faulthandler.dump_traceback_later(45,repeat=False)
mark('setup')
try:
 ocean=owner()
 carry=ocean.prepared.with_vertical_grid(ocean.initial,widths=ocean.initial.variables.dzt+0.3*jnp.asarray([4.,-2.,-3.,1.]))
 reference=RefinedGeometry(ocean,2)
 engine=FiniteGeometryError(reference,carry,{},2)
 for name in ('unpack','initial','compare','operator_change'):
  original=getattr(engine,name)
  def measured(*args,_original=original,_name=name,**kwargs):
   mark(_name)
   value=_original(*args,**kwargs)
   jax.block_until_ready(value)
   mark(_name+'_complete')
   return value
  setattr(engine,name,measured)
 for name, model in [('coarse',engine.coarse),('fine',engine.fine)]:
  original=model.step
  def measured_step(*args,_original=original,_name=name,**kwargs):
   mark(_name+'_step')
   value=_original(*args,**kwargs)
   jax.block_until_ready(value)
   mark(_name+'_step_complete')
   return value
  model.step=measured_step
 point=engine.codec.pack((carry,{}))
 mark('ordinary_evaluate')
 ordinary=engine.evaluate(point)
 report['ordinary']=ordinary
 mark('ordinary_complete')
 engine.key,engine.ends,engine.result=None,None,None
 mark('callback_evaluate')
 wrapped=np.asarray(engine.transformed(point)(point))
 np.testing.assert_allclose(wrapped,ordinary,rtol=1e-12,atol=1e-12)
 report['wrapped']=wrapped
 report['status']='passed'
 mark('complete')
except Exception as error:
 report.update(status='error',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
 mark('error')
 raise
finally:
 faulthandler.cancel_dump_traceback_later()
