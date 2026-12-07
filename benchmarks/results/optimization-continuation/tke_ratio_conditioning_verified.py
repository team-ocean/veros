"""Check cancellation in native TKE damping on a saved early carry."""

from pathlib import Path
import hashlib,json,time
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from veros.core.tke import set_tke_diffusivities_kernel
from veros.routines import tracing_context

root=Path(__file__).parent
path=root/'tke-ratio-conditioning-verified.json'
assert not path.exists()
parent=root/'early-field-frontier/products.json'
prior=json.loads(parent.read_text())
assert prior['status']=='measured' and prior['trigger_day']==4
reference=next(row for row in prior['snapshots'] if Path(row['path']).name=='state-3-base.npz')
snapshot=Path(reference['path'])
assert hashlib.sha256(snapshot.read_bytes()).hexdigest()==reference['sha256']
config=prior['config']
started=time.perf_counter()
report=dict(status='running',config=config,provenance=collect(config,source_directory=root/'sources'),
            probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            parent=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),snapshot=reference,
            scope='Native damping-ratio arithmetic on one saved carry and its accumulated tangent. An equivalent own-buoyancy-branch expression is a numerical diagnostic, not adopted physics or a ten-year fix.')
def save():
    report['seconds']=time.perf_counter()-started
    write_result(path,report)
save()
ocean=ResearchOcean(config,CASES['perturbation_trajectory'])
provider=Response(ocean,(2,3,6,7),config).finite_provider()
provider.activate('tangent')
point=jnp.zeros(4)
direction=jnp.arange(1,5,dtype=point.dtype)
direction/=jnp.linalg.norm(direction)
template,_=provider.controls(point,0,0)
_,(dt,_)=jax.jvp(lambda z:provider.controls(z,0,0),(point,),(direction,))
with np.load(snapshot) as data:
    carry=ocean.prepared.replace_variables(template,**{n:jnp.asarray(data[n]) for n in template.variables.fields()})
    tangent=ocean.prepared.replace_variables(dt,**{n:jnp.asarray(data['tangent_'+n]) for n,v in dt.variables.items() if v.dtype!=jax.dtypes.float0})

def rates(c):
    vs=c.variables
    with tracing_context():
        result=set_tke_diffusivities_kernel(ocean.prepared._make_state(vs))
    n=jnp.sqrt(jnp.maximum(1e-12,vs.Nsqr[...,vs.tau]))
    buoyancy=jnp.sqrt(2)*result.sqrttke/n*vs.maskW
    own=(result.mxl==buoyancy)&(buoyancy>ocean.sim.state.settings.mxl_min*(1+1e-8))&vs.maskW
    original=result.sqrttke/result.mxl
    alternative=jnp.where(own,n/jnp.sqrt(2),original)
    return jnp.stack((original,alternative)),own

(values,own),(products,_)=jax.jvp(jax.jit(rates),(carry,),(tangent,))
mask=np.array(own,copy=True)
mask[:2]=mask[-2:]=False
mask[:,:2]=mask[:,-2:]=False
v,p=np.asarray(values),np.asarray(products)
active_difference=p[0][mask]-p[1][mask]
report.update(status='measured',own_buoyancy_points=int(mask.sum()),
              primal_max_difference=float(np.max(abs(v[0]-v[1]))),
              active_tangent_max_difference=float(np.max(abs(active_difference),initial=0)),
              active_tangent_difference_norm=float(np.linalg.norm(active_difference)),
              active_original_tangent_norm=float(np.linalg.norm(p[0][mask])),
              active_alternative_tangent_norm=float(np.linalg.norm(p[1][mask])),
              mixing_length_choice=ocean.sim.state.settings.tke_mxl_choice)
save()
