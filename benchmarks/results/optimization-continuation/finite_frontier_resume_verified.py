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

root = Path(__file__).parent/'finite-frontier-resume-verified'
root.mkdir(exist_ok=True)
path = root/'products.json'
assert not path.exists()
parent = root.parent/'failure-window/products.json'
previous = json.loads(parent.read_text())
references = {str(Path(row['path']).resolve()): row for row in previous['state_snapshots']}
config = dict(setup='global_4deg', physics='default', mode='study', steps=360,
              spinup_steps=0, neutral_policy='nonstable', ram_checkpoints=16,
              disk_checkpoints=0, device='cpu')
started = time.perf_counter()
report = dict(status='running', config=config, provenance=collect(config, source_directory=root/'sources'),
              probe_source_snapshot=__file__, probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              parent=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
              inputs=[], measurements=[], snapshots=[],
              scope='Continue recorded CPU carries and accumulated tangents from day 1080 for at most 360 more days. Stop at the first six-day sampled scalar multi-scale failure. A sampled frontier is not a causal bracket or full ten-year acceptance.')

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
for offset in range(361):
    if offset:
        _,dc = provider.tangent_step(base,parameters,dc,dp)
        base,_ = ocean.prepared.step(base,parameters=parameters)
        updated=[]
        for eps,plus,pp,minus,pm in pairs:
            plus,_=ocean.prepared.step(plus,parameters=pp)
            minus,_=ocean.prepared.step(minus,parameters=pm)
            updated.append((eps,plus,pp,minus,pm))
        pairs=updated
    if offset%6:
        continue
    value,product = jax.jvp(ocean.observe,(base,),(dc,))
    sample = dict(step=1080+offset, heat_value=float(value[ocean.heat_index]), amoc_value=float(value[ocean.amoc_index]),
                  heat_jvp=float(product[ocean.heat_index]),amoc_jvp=float(product[ocean.amoc_index]),finite_differences=[])
    matches=dict(heat=0,amoc=0)
    for eps,plus,pp,minus,pm in pairs:
        for carry in (base,plus,minus):ocean.prepared.check_status(carry)
        fd=(ocean.observe(plus)-ocean.observe(minus))/(2*eps)
        row=dict(epsilon=eps,heat=float(fd[ocean.heat_index]),amoc=float(fd[ocean.amoc_index]))
        for name in matches:
            matches[name]+=int(np.isclose(row[name],sample[name+'_jvp'],rtol=2e-3,atol=1e-8))
        sample['finite_differences'].append(row)
    sample['matches']=matches
    report['measurements'].append(sample)
    save()
    if min(matches.values())>=2:
        continue
    report['first_sampled_failure']=sample['step']
    cases=[('base',base,parameters)]+[(f'plus-{i}',p,pp) for i,(_,p,pp,m,pm) in enumerate(pairs)]+[(f'minus-{i}',m,pm) for i,(_,p,pp,m,pm) in enumerate(pairs)]
    for label,carry,parameters in cases:
        target=root/f'state-{sample["step"]}-{label}.npz'
        arrays={n:np.asarray(v) for n,v in carry.variables.items()}
        arrays.update(failure_code=np.asarray(carry.failure_code),failed_iteration=np.asarray(carry.failed_iteration))
        arrays.update({f'parameter_{n}':np.asarray(v) for n,v in parameters.items() if v is not None})
        if label=='base':arrays.update({f'tangent_{n}':np.asarray(v) for n,v in dc.variables.items() if v.dtype!=jax.dtypes.float0})
        np.savez_compressed(target,**arrays)
        report['snapshots'].append(dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
        save()
    break
report['status']='measured'
save()
