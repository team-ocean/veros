"""Resume saved day-1080 carries until the next sampled derivative failure."""

from pathlib import Path
import hashlib
import json
import time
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

root = Path(__file__).parent/'finite-frontier-decomposition'
root.mkdir(exist_ok=True)
path = root/'products.json'
assert not path.exists()
parent = root.parent/'failure-window/products.json'
previous = json.loads(parent.read_text())
references = {str(Path(row['path']).resolve()): row for row in previous['state_snapshots']}
config = dict(setup='global_4deg', physics='default', mode='study', steps=6,
              spinup_steps=0, neutral_policy='nonstable', ram_checkpoints=16,
              disk_checkpoints=0, device='cpu')
started = time.perf_counter()
report = dict(status='running', config=config, provenance=collect(config, source_directory=root/'sources'),
              probe_source_snapshot=__file__, probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              parent=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
              inputs=[], measurements=[], snapshots=[],
              scope='Daily one-step transport of incoming finite secants from recorded CPU day 1080 to 1086. Decompose scalar accumulated mismatch into propagated incoming error and the local secant defect. No full ten-year acceptance or unique causal attribution.')

def save():
    report['seconds'] = time.perf_counter()-started
    write_result(path,report)

save()
ocean = ResearchOcean(config, CASES['perturbation_trajectory'])
response = Response(ocean,(2,3,6,7),config)
provider = response.finite_provider()
provider.activate('tangent')
point = jnp.zeros(4)
direction = jnp.arange(1,5,dtype=point.dtype)
direction /= jnp.linalg.norm(direction)
template, parameter_template = provider.controls(point,0,0)
_,(tangent_template,dp) = jax.jvp(lambda z:provider.controls(z,0,0),(point,),(direction,))

def restore(label):
    source = root.parent/'failure-window'/f'window-cpu-state-1080-{label}.npz'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert references[str(source)]['sha256'] == digest
    report['inputs'].append(dict(path=str(source),sha256=digest))
    with np.load(source) as data:
        carry = ocean.prepared.replace_variables(template, **{n:jnp.asarray(data[n]) for n in template.variables.fields()})
        carry = carry._replace(failure_code=jnp.asarray(data['failure_code']),failed_iteration=jnp.asarray(data['failed_iteration']))
        parameters = {n:jnp.asarray(data['parameter_'+n]) if 'parameter_'+n in data else v for n,v in parameter_template.items()}
        if label == 'base':
            changes = {n:jnp.asarray(data['tangent_'+n]) for n,v in tangent_template.variables.items() if v.dtype!=jax.dtypes.float0}
            tangent = ocean.prepared.replace_variables(tangent_template,**changes)
            return carry,parameters,tangent
    return carry,parameters

base,parameters,dc = restore('base')
pairs = [(eps,*restore(f'plus-{i}'),*restore(f'minus-{i}')) for i,eps in enumerate((1e-5,3e-6,1e-6))]
old = previous['measurements'][-1]
assert old['step'] == 1080
value,product = jax.jvp(ocean.observe,(base,),(dc,))
np.testing.assert_allclose(np.asarray(value)[[ocean.heat_index,ocean.amoc_index]],
                           [old['heat_value'],old['amoc_value']],rtol=1e-12,atol=1e-12)
np.testing.assert_allclose(np.asarray(product)[[ocean.heat_index,ocean.amoc_index]],
                           [old['heat_jvp'],old['amoc_jvp']],rtol=1e-12,atol=1e-12)
report['restored_observations_and_products_match_parent'] = True
save()
for offset in range(1,7):
    _,next_dc = provider.tangent_step(base,parameters,dc,dp)
    next_base,_ = ocean.prepared.step(base,parameters=parameters)
    next_value,next_product = jax.jvp(ocean.observe,(next_base,),(next_dc,))
    row = dict(step=1080+offset,heat_jvp=float(next_product[ocean.heat_index]),
               amoc_jvp=float(next_product[ocean.amoc_index]),pairs=[])
    updated=[]
    for eps,plus,pp,minus,pm in pairs:
        def secant(a,b):
            if jnp.issubdtype(a.dtype,jnp.inexact):return (a-b)/(2*eps)
            assert np.array_equal(a,b), 'Discrete signed carries differ'
            return np.zeros(a.shape,dtype=jax.dtypes.float0)
        incoming = jax.tree.map(secant,plus,minus)
        input_secant = jax.tree.map(secant,pp,pm)
        _,transport = provider.tangent_step(base,parameters,incoming,input_secant)
        transported_product = jax.jvp(ocean.observe,(next_base,),(transport,))[1]
        next_plus,_ = ocean.prepared.step(plus,parameters=pp)
        next_minus,_ = ocean.prepared.step(minus,parameters=pm)
        for carry in (next_base,next_plus,next_minus):ocean.prepared.check_status(carry)
        fd = (ocean.observe(next_plus)-ocean.observe(next_minus))/(2*eps)
        wet=np.asarray(base.variables.maskW[2:-2,2:-2])>0
        p=plus.variables.tke[2:-2,2:-2,:,plus.variables.tau]
        m=minus.variables.tke[2:-2,2:-2,:,minus.variables.tau]
        sample=dict(epsilon=eps,incoming_tke_positivity_crossings=int(np.sum(np.asarray((p>0)!=(m>0))&wet)),scalar={})
        for name,index in [('heat',ocean.heat_index),('amoc',ocean.amoc_index)]:
            ad,t,f=float(next_product[index]),float(transported_product[index]),float(fd[index])
            sample['scalar'][name]=dict(ad=ad,finite_difference=f,transported_incoming_secant=t,
                                       accumulated_error=f-ad,transported_incoming_error=t-ad,
                                       local_secant_defect=f-t,
                                       original_tolerance_pass=bool(np.isclose(f,ad,rtol=2e-3,atol=1e-8)))
        row['pairs'].append(sample)
        updated.append((eps,next_plus,pp,next_minus,pm))
    base,dc,pairs=next_base,next_dc,updated
    report['measurements'].append(row)
    save()
report['status']='measured'
save()
