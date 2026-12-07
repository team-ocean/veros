"""Replay the completed terminal heat descent without any new ocean evaluation."""
from pathlib import Path
import hashlib
import json
import time
import os
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false")

from benchmarks.ad_demos.baseline import configure
configure('gpu')
import jax
jax.config.update("jax_platform_name", "gpu")
assert jax.devices()[0].platform == "gpu"
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.common import descend

root = Path(__file__).resolve().parent
output = root/'terminal-heat-completed-replay-gpu-bound.json'
assert not output.exists()
paths = [root/name/'result.json' for name in ('public-tke-terminal-objective','public-tke-terminal-heat-first-step','public-tke-terminal-heat-second-step','public-tke-terminal-heat-optimization')]
zero,first,second,completed = [json.loads(path.read_text()) for path in paths]
assert completed['completed_heat_optimization'] and completed['status'] in ('passed','failed')
assert all(row['status']=='completed' and row['ordinary_endpoint_changed_fields']==[] for row in completed['gradients'])
source = Path('benchmarks/ad_demos/common.py')
assert hashlib.sha256(source.read_bytes()).hexdigest()==completed['provenance']['source_sha256'][str(source)]
for parent in (first,second,completed):
    assert hashlib.sha256(Path(parent['producer']['path']).read_bytes()).hexdigest()==parent['producer']['sha256']
    for ref in parent['parents']:
        assert hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()==ref['sha256']
values = {tuple([0.]*4):zero['terminal_loss']['value']}
gradients = {tuple([0.]*4):(zero['terminal_loss']['value'],jnp.asarray(first['reused_initial_gradient']))}
gradients[tuple(first['heat_controls'])] = (second['stage_loss_history'][0],jnp.asarray(second['reused_starting_gradient']))
for parent in (first,second):
    for row in parent['evaluations']:
        assert row['status']=='completed'
        values[tuple(row['controls'])] = row['loss']
        for ref in row['snapshots']:
            assert hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()==ref['sha256']
for row in completed['evaluations']:
    assert row['status']=='completed'
    values[tuple(row['controls'])] = row['value']
    ref = row['endpoint']
    assert hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()==ref['sha256']
for row in completed['gradients']:
    gradients[tuple(row['controls'])] = row['value'],jnp.asarray(row['gradient'])
    for ref in (row['endpoint'],row['physical_initial_cotangent']):
        assert hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()==ref['sha256']
requested = []

def scalar(z):
    key = tuple(np.asarray(z))
    requested.append(dict(kind='value',controls=list(key)))
    assert key in values,key
    return jnp.asarray(values[key])

def derivative(z):
    key = tuple(np.asarray(z))
    requested.append(dict(kind='gradient',controls=list(key)))
    assert key in gradients,key
    values[key] = gradients[key][0]
    return gradients[key]

started = time.perf_counter()
progress,diagnostic = [],{}
fit,history = descend(scalar,jnp.asarray(second['heat_controls']),iterations=6,radius=1,diagnostics=diagnostic,on_iteration=progress.append,value_and_grad_fn=derivative)
assert progress==completed['progress']
assert fit.tolist()==completed['metrics']['heat_controls']
assert second['heat_loss_history'][:-1]+history==completed['metrics']['heat_loss_history']
prior_steps = first['progress'][-1]['accepted_steps']+second['progress'][-1]['accepted_steps']
diagnostic['max_iterations']=8
diagnostic['accepted_iterations']+=len(prior_steps)
diagnostic['accepted_steps']=prior_steps+diagnostic['accepted_steps']
assert diagnostic==completed['metrics']['heat_optimizer']
# Replay all eight original iterations as an additional composition check.
full_diagnostic = {}
full_fit,full_history = descend(scalar,jnp.zeros(4),iterations=8,radius=1,diagnostics=full_diagnostic,value_and_grad_fn=derivative)
assert full_fit.tolist()==fit.tolist()
assert np.allclose(full_history,completed['metrics']['heat_loss_history'],rtol=1e-12,atol=1e-10)
assert full_diagnostic==diagnostic
write_result(output,dict(status='passed',producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),parents=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],source_sha256={str(source):hashlib.sha256(source.read_bytes()).hexdigest()},original_six_iteration_progress_replayed=True,full_eight_iteration_composition_verified=True,controls=fit.tolist(),optimizer=diagnostic,requested=requested,checks=completed['checks'],scientific_status=completed['status'],new_ocean_steps=0,completed_case=False,seconds=time.perf_counter()-started,scope='Exact cached replay of the remaining six iterations and their final gradient diagnostics, plus all eight original radius-one iterations composed with the two preserved stages. No new ocean trajectory, tangent or adjoint. Verify all saved endpoints/cotangents and keep stage checks and physical-policy scope. Does not promote the default-policy perturbation case or certify constrained stationarity.'))
print('Completed heat descent and original eight-iteration composition verified')
