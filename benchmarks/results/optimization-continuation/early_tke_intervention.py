"""One-step transport of saved incoming finite perturbations; no spinup replay."""
from pathlib import Path
import hashlib
import json
import time

from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

root = Path('benchmarks/results/optimization-continuation')
path = root / 'early-tke-intervention.json'
assert not path.exists(), 'Preserve earlier measurements'
source_root = Path('benchmarks/results/optimization-continuation/early-defect')
parent = source_root / 'products.json'
previous = json.loads(parent.read_text())
config = dict(setup='global_4deg', physics='default', mode='study', steps=1,
              spinup_steps=0, neutral_policy='nonstable', ram_checkpoints=16,
              disk_checkpoints=0, device='cpu')
started = time.perf_counter()
report = dict(status='running', config=config, measurements=[], inputs=[],
              provenance=collect(config, source_directory=root/'sources'),
              parent_report=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
              probe_source_snapshot=__file__, probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              scope='CPU one-step comparison at saved CPU day-two states. Diagnostic intervention removes only the two sign-crossing TKE perturbations. Original full trajectory and acceptance remain unchanged.')
def save():
    report['seconds'] = time.perf_counter()-started
    write_result(path, report)
save()
ocean = ResearchOcean(config, CASES['perturbation_trajectory'])
response = Response(ocean, (2,3,6,7), config)
provider = response.finite_provider()
provider.activate('tangent')
template, parameters = provider.controls(jnp.zeros(4), 0, 0)
def restore(label):
    source = source_root / f'early-cpu-state-2-{label}.npz'
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest==next(r['sha256'] for r in previous['state_snapshots'] if r['path']==str(source))
    report['inputs'].append(dict(path=str(source), sha256=digest))
    with np.load(source) as data:
        carry = ocean.prepared.replace_variables(template, **{n:jnp.asarray(data[n]) for n in template.variables.fields()})
        carry = carry._replace(failure_code=jnp.asarray(data['failure_code']), failed_iteration=jnp.asarray(data['failed_iteration']))
        p = {n:jnp.asarray(data['parameter_'+n]) if 'parameter_'+n in data else v for n,v in parameters.items()}
    ocean.prepared.check_status(carry)
    return carry, p
base,p = restore('base')
expected = next(r for r in previous['measurements'] if r['step']==2)
observed = np.asarray(ocean.observe(base))[[ocean.heat_index,ocean.amoc_index]]
assert np.allclose(observed,[expected['heat_value'],expected['amoc_value']],rtol=1e-12,atol=1e-12)
next_base,_ = ocean.prepared.step(base, parameters=p)
ocean.prepared.check_status(next_base)
for intervention in (False,True):
    i,epsilon=0,1e-4
    plus,pp=restore('plus-0');minus,pm=restore('minus-0')
    tau=base.variables.tau
    crossings=((plus.variables.tke[...,tau]>0)!=(minus.variables.tke[...,tau]>0))&base.variables.maskW
    assert int(jnp.sum(crossings[2:-2,2:-2]))==2
    if intervention:
        def remove(carry):
            values=carry.variables.tke.at[...,tau].set(jnp.where(crossings,base.variables.tke[...,tau],carry.variables.tke[...,tau]))
            return ocean.prepared.replace_variables(carry,tke=values)
        plus,minus=remove(plus),remove(minus)
    def secant(a,b):
        if jnp.issubdtype(a.dtype,jnp.inexact):
            return (a-b)/(2*epsilon)
        assert np.array_equal(a,b), 'Discrete carries differ between perturbation signs'
        return np.zeros(a.shape,dtype=jax.dtypes.float0)
    incoming = jax.tree_util.tree_map(secant,plus,minus)
    dp = jax.tree_util.tree_map(secant,pp,pm)
    _,product = provider.tangent_step(base,p,incoming,dp)
    _,transported = jax.jvp(ocean.observe,(next_base,),(product,))
    next_plus,_ = ocean.prepared.step(plus,parameters=pp)
    next_minus,_ = ocean.prepared.step(minus,parameters=pm)
    for carry in (next_plus,next_minus):
        ocean.prepared.check_status(carry)
    direct = (ocean.observe(next_plus)-ocean.observe(next_minus))/(2*epsilon)
    row = dict(epsilon=epsilon,remove_crossing_tke_perturbations=intervention,scalar={},fields={})
    for name,index in [('heat',ocean.heat_index),('amoc',ocean.amoc_index)]:
        a,f = float(transported[index]),float(direct[index])
        row['scalar'][name]=dict(transported_incoming_secant=a,outgoing_secant=f,
                                passed=bool(np.isclose(f,a,rtol=2e-3,atol=1e-8)))
    for name,mask in [('temp','maskT'),('salt','maskT'),('tke','maskW')]:
        wet = np.asarray(getattr(next_base.variables,mask)[2:-2,2:-2])>0
        a = np.asarray(getattr(product.variables,name)[2:-2,2:-2,:,next_base.variables.tau])[wet]
        f = np.asarray((getattr(next_plus.variables,name)[2:-2,2:-2,:,next_plus.variables.tau]-getattr(next_minus.variables,name)[2:-2,2:-2,:,next_minus.variables.tau])/(2*epsilon))[wet]
        row['fields'][name]=dict(relative_error=float(np.linalg.norm(f-a)/max(np.linalg.norm(a),1e-30)),secant_norm=float(np.linalg.norm(f)),product_norm=float(np.linalg.norm(a)))
    report['measurements'].append(row)
    save()
    print(json.dumps(row),flush=True)
report['status']='measured'
save()
