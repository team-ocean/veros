"""Locate GPU host-callback reentry failures before another ocean experiment."""
from pathlib import Path
import hashlib
import os
import time
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false")
from benchmarks.ad_demos.baseline import configure
configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from veros.backend import device_callback
from benchmarks.ad_demos.__main__ import write_result
root = Path(__file__).parent
output = root / "gpu-callback-large-transfer-probe.json"
assert not output.exists()
started=time.perf_counter()
report=dict(status="running",phase="setup",producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), samples=[])
def save():
 report['seconds']=time.perf_counter()-started
 write_result(output,report)
save()
device=jax.devices('gpu')[0]
point=jnp.arange(262144,dtype=jnp.float64)
spec=jax.ShapeDtypeStruct(point.shape,point.dtype)
for name,operation in [('gpu_arithmetic',jax.jit(lambda x:2*x)), ('nested_cpu_callback',jax.jit(lambda x:jax.pure_callback(lambda a:2*np.asarray(a),spec,x)))]:
 report['phase']=name;save()
 callback=device_callback(lambda x:np.asarray(operation(x)),device)
 actual=np.asarray(jax.jit(lambda x:jax.pure_callback(callback,spec,x))(point))
 np.testing.assert_array_equal(actual,2*np.arange(262144,dtype=np.float64))
 report['samples'].append(dict(name=name,value=actual[:3]));save()
report.update(status='passed',phase='complete');save()
