"""Locate one-step geometry derivative discrepancies before ocean integration."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES

root=Path(__file__).parent
parent=root/'research-global-channel-production-products.json'
prior=json.loads(parent.read_text())
assert prior['status']=='failed'
output=root/'research-global-geometry-control-products.json'
assert not output.exists()
started=time.perf_counter()
report=dict(status='running',phase='setup',config=prior['config'],directions=[],
            producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
            parent=dict(path=str(parent.resolve()),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
            provenance=collect(prior['config'],source_directory=root/(output.stem+'-sources')),
            scope='Production geometry controls only, with no native timestep or transpose. Independent basis directions and two finite differences locate the transformed field discrepancy before longer runs.',
            new_ocean_timestep_calls=0)

def save():
    report['seconds']=time.perf_counter()-started
    write_result(output,report)

save()
try:
    ocean=ResearchOcean(report['config'],CASES['geometry_trajectory'])
    point=jnp.zeros(4)
    def control(z):
        return ocean.controls(jnp.zeros(16).at[12:16].set(z))[0]
    ordinary=control(point)
    fields=('temp','salt','u','v','w','rho','Nsqr','ht','dzt','hfacT','hfacU','hfacV','psi','kappaM','kappaH')
    for index,label in enumerate(('sill_depth','basin_depth','vertical_grid','channel_opening')):
        report['phase']=label
        save()
        direction=jnp.eye(4)[index]
        _,tangent=jax.jvp(control,(point,),(direction,))
        row=dict(control=label,samples=[])
        report['directions'].append(row)
        for epsilon in (1e-5,1e-6):
            plus,minus=control(point+epsilon*direction),control(point-epsilon*direction)
            ocean.prepared.check_status(plus);ocean.prepared.check_status(minus)
            sample=dict(epsilon=epsilon,fields={})
            for name in fields:
                a=np.asarray(getattr(tangent.variables,name))
                b=np.asarray((getattr(plus.variables,name)-getattr(minus.variables,name))/(2*epsilon))
                diff=a-b
                relative=float(np.linalg.norm(diff)/max(np.linalg.norm(a),np.linalg.norm(b),1e-20))
                location=np.unravel_index(np.argmax(abs(diff)),diff.shape)
                sample['fields'][name]=dict(relative_error=relative,ad_norm=float(np.linalg.norm(a)),
                    fd_norm=float(np.linalg.norm(b)),max_error=float(np.max(abs(diff))),
                    index=list(map(int,location)),ad_at_max=float(a[location]),fd_at_max=float(b[location]))
            row['samples'].append(sample)
            save()
    report.update(status='measured',phase='complete')
except Exception as error:
    import traceback
    report.update(status='error',error=dict(type=type(error).__name__,message=str(error)),traceback=traceback.format_exc())
    save()
    raise
save()
print(dict(status=report['status'],seconds=report['seconds'],directions=[dict(control=r['control'],worst=max(r['samples'][0]['fields'],key=lambda n:r['samples'][0]['fields'][n]['relative_error'])) for r in report['directions']]))
