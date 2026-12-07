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
path=root/'tke-error-attribution.json'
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
            scope='Native day-three error decomposition by incoming field. Linear projections identify one-step TKE amplification without modifying the primal trajectory; no ten-year or unique causal claim.')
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
template,parameters=provider.controls(point,0,0)
_,(dt,_)=jax.jvp(lambda z:provider.controls(z,0,0),(point,),(direction,))
with np.load(snapshot) as data:
    carry=ocean.prepared.replace_variables(template,**{n:jnp.asarray(data[n]) for n in template.variables.fields()})
    tangent=ocean.prepared.replace_variables(dt,**{n:jnp.asarray(data['tangent_'+n]) for n,v in dt.variables.items() if v.dtype!=jax.dtypes.float0})

signed=[]
for label in ('plus','minus'):
    ref=next(row for row in prior['snapshots'] if Path(row['path']).name==f'state-3-{label}.npz')
    source=Path(ref['path'])
    assert hashlib.sha256(source.read_bytes()).hexdigest()==ref['sha256']
    report.setdefault('signed_snapshots',[]).append(ref)
    with np.load(source) as data:
        signed.append(ocean.prepared.replace_variables(template,**{n:jnp.asarray(data[n]) for n in template.variables.fields()}))
epsilon=1e-5
errors={n:(getattr(signed[0].variables,n)-getattr(signed[1].variables,n))/(2*epsilon)-v
        for n,v in tangent.variables.items() if v.dtype!=jax.dtypes.float0}
next_base,_=ocean.prepared.step(carry,parameters=parameters)
wet=np.asarray(next_base.variables.maskW[2:-2,2:-2])>0
products={}
report['groups']=[]
for group,names in [('all',set(errors)),('tke',{'tke'}),('dtke',{'dtke'}),
                    ('other',set(errors)-{'tke','dtke'}),('surface_tke',{'tke'})]:
    values={n:errors[n] if n in names else jnp.zeros_like(v) for n,v in errors.items()}
    if group=='surface_tke':
        values['tke']=jnp.zeros_like(values['tke']).at[:,:,-1,carry.variables.tau].set(values['tke'][:,:,-1,carry.variables.tau])
    seed=ocean.prepared.replace_variables(dt,**values)
    _,product=provider.tangent_step(carry,parameters,seed,{n:jnp.zeros_like(v) for n,v in parameters.items()})
    field=np.asarray(product.variables.tke[2:-2,2:-2,:,next_base.variables.tau])
    products[group]=field
    input_field=np.asarray(seed.variables.tke[2:-2,2:-2,:,carry.variables.tau])[wet]
    norm=float(np.linalg.norm(field[wet]))
    location=np.unravel_index(np.argmax(abs(field)*wet),field.shape)
    row=dict(group=group,input_current_tke_norm=float(np.linalg.norm(input_field)),
             output_current_tke_norm=norm,max_output_index=list(map(int,location)),
             max_output_value=float(field[location]))
    if row['input_current_tke_norm']:
        row['current_tke_amplification']=norm/row['input_current_tke_norm']
    report['groups'].append(row)
    save()
expected=prior['measurements'][-1]['pairs'][0]['fields']['tke']['transported_incoming_error_norm']
np.testing.assert_allclose(report['groups'][0]['output_current_tke_norm'],expected,rtol=1e-7,atol=1e-12)
linearity=float(np.linalg.norm((products['all']-products['tke']-products['dtke']-products['other'])[wet]))
assert linearity<1e-10
report.update(status='measured',linearity_error_norm=linearity)
save()

