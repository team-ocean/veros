from pathlib import Path
import faulthandler,signal,traceback,sys,json,time
faulthandler.enable()
faulthandler.dump_traceback_later(45)
def interrupted(signum,frame):
    traceback.print_stack(frame,file=sys.stderr)
    raise SystemExit(128+signum)
signal.signal(signal.SIGTERM,interrupted)
from benchmarks.ad_demos.baseline import configure
configure('cpu')
print('configured',flush=True)
from veros import runtime_settings
object.__setattr__(runtime_settings,'pyom_compatibility_mode',True)
import numpy as np
np.random.seed(17)
from veros.pyom_compat import get_random_state
print('creating paired states',flush=True)
state,pyom=get_random_state('env/verification-work/pyom/py_src/pyOM_code.cpython-314-x86_64-linux-gnu.so',extra_settings=dict(nx=70,ny=60,nz=50,dt_tracer=3600,dt_mom=3600))
print('paired states ready',flush=True)
from veros.core import advection
advection.calculate_velocity_on_wgrid(state)
print('native ready',flush=True)
pyom.calculate_velocity_on_wgrid()
print('fortran ready',flush=True)
pyom.main_module.u_wgrid[..., -1]*=2
pyom.main_module.v_wgrid[..., -1]*=2
sys.path.insert(0,str(Path('test/pyom_consistency').resolve()))
from test_base import compare_state
compare_state(state,pyom)
print('comparison passed',flush=True)
faulthandler.cancel_dump_traceback_later()
