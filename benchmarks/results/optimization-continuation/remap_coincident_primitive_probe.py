"""Check cumulative reconstruction derivatives at nonbinary coincident faces."""
from pathlib import Path
import hashlib
import time
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
from veros.remapping import remap_cell_averages,remap_column_inventories
from benchmarks.ad_demos.__main__ import write_result

output=Path(__file__).with_name('remap-coincident-primitive-probe.json')
assert not output.exists()
started=time.perf_counter()
rng=np.random.default_rng(781)
rows=[]
for levels in (3,4,15):
    widths=jnp.asarray(rng.uniform(10,400,size=(6,levels)))
    values=jnp.full_like(widths,35.)
    direction=jnp.asarray(rng.normal(size=widths.shape))
    for kind,remap in [('cell',remap_cell_averages),('column',remap_column_inventories)]:
        if kind=='cell':
            direction=direction-direction.mean(axis=-1,keepdims=True)
        fun=lambda w:remap(values,widths,w)
        _,ad=jax.jvp(fun,(widths,),(direction,))
        expected=-35*direction.sum(axis=-1,keepdims=True)/widths.sum(axis=-1,keepdims=True) if kind=='column' else jnp.zeros((6,1))
        samples=[]
        for epsilon in (1e-4,1e-5):
            fd=(fun(widths+epsilon*direction)-fun(widths-epsilon*direction))/(2*epsilon)
            samples.append(dict(epsilon=epsilon,max_error=float(jnp.max(abs(ad-fd)))))
        rows.append(dict(levels=levels,kind=kind,widths=np.asarray(widths).tolist(),direction=np.asarray(direction).tolist(),
                         tangent=np.asarray(ad).tolist(),expected=np.asarray(expected).tolist(),
                         analytic_max_error=float(jnp.max(abs(ad-expected))),samples=samples))
result=dict(status='measured',rows=rows,seconds=time.perf_counter()-started,new_ocean_timestep_calls=0,
            producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
write_result(output,result)
print([(r['levels'],r['kind'],r['analytic_max_error']) for r in rows])
