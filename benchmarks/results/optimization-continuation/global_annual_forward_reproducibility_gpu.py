"""Separate annual forward repeatability from monthly-observer instrumentation."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import traceback

root = Path(__file__).resolve().parent
parent_names = ('global-seasonal-prepared-product-audit-gpu/result.json', 'global-seasonal-monthly-stationarity-gpu/result.json', 'global-seasonal-residual-fields.json', 'current-global-source-compatibility.json')
paths = [root/name for name in parent_names]
audit, failed, partition, compatibility = [json.loads(path.read_text()) for path in paths]
assert audit['status']=='measured' and failed['status']=='error' and compatibility['status']=='passed'
for record in compatibility['sources']:
    assert hashlib.sha256(Path(record['path']).read_bytes()).hexdigest()==record['after_sha256'],record['path']
os.environ.update(JAX_PLATFORMS='cuda,cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',JAX_COMPILATION_CACHE_DIR='.cache/optimization-debug/resume/jax-gpu')
from benchmarks.ad_demos.baseline import configure
configure('gpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros import runtime_settings
from veros.adjustment import ImplicitResponse
from veros.ocean_response import OceanMap
import veros.checkpointing as checkpointing

directory = root/'global-annual-forward-reproducibility-gpu'
assert not directory.exists()
directory.mkdir()
output = directory/'result.json'
started = time.perf_counter()
config = dict(audit['config'],artifact_directory=str(directory))
report = dict(status='running', config=config, producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parents=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths], provenance=collect(config,source_directory=directory/'sources'), runs=[], comparisons=[], new_ocean_steps=0, completed_case=False, scope='Repeat the saved twentieth-year native annual map twice without observations, then retain monthly carry references through a wrapper around the unchanged compiled step. Evaluate observations only after all 360 ordinary steps finish. Compare all packed fields to each other and to the archived endpoint; check the input and all source hashes. No derivative, root or stationarity is accepted. Monthly continuation requires its own subsequent verified execution.')

def save():
    report['seconds']=time.perf_counter()-started
    write_result(output,report)

def reject(*args,**kwargs):
    raise AssertionError('Forward reproducibility audit must not execute an implicit solve, derivative or checkpoint store')

ImplicitResponse.__init__=checkpointing.CheckpointStore.__init__=reject
save()
try:
    ocean = ResearchOcean(config,CASES['geometry_seasonal'])
    for name,expected in compatibility['runtime_requirements'].items():
        assert getattr(runtime_settings,name)==expected,name
    assert 'veros.core.external.solvers.petsc_jax' not in sys.modules
    _,parameters = ocean.controls(jnp.zeros(16,dtype=jnp.float64))
    model = OceanMap(ocean.prepared,parameters,ocean.observe,period_steps=360,phases=tuple(i/12 for i in range(12)),ram_checkpoints=4)
    model.product=model.transpose=model.observation_product=model.observation_transpose=reject
    ref = audit['native_product']
    assert hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()==ref['sha256']
    with np.load(ref['path']) as arrays:
        state,inputs,archived = [arrays[name] for name in ('state','inputs','value')]
    initial_state,input_copy=state.copy(),inputs.copy()
    assert state.size==model.state.size==2332800
    assert [(name,len(indices)) for name,indices,_ in model.state.fields]==[(row['field'],row['coordinates']) for row in partition['fields']]
    report['model_settings']=dict(ocean.sim.state.settings.items())
    values={'archived':archived}

    def compare(left,right):
        a,b=values[left],values[right]
        row=dict(left=left,right=right,bitwise_equal=bool(np.array_equal(a,b)),maximum_scaled_error=float(np.max(abs(a-b))),fields=[])
        offset=0
        for field in partition['fields']:
            count=field['coordinates']
            difference=a[offset:offset+count]-b[offset:offset+count]
            row['fields'].append(dict(field=field['field'],maximum_scaled_error=float(np.max(abs(difference))),maximum_physical_error=float(np.max(abs(difference)))*field['physical_scale'],different_coordinates=int(np.count_nonzero(difference))))
            offset+=count
        assert offset==state.size
        report['comparisons'].append(row)
        save()
        return row['bitwise_equal']

    def run(label):
        report['phase']=label
        save()
        begin=time.perf_counter()
        value=np.asarray(model.mapping(state,inputs))
        assert np.isfinite(value).all() and np.array_equal(state,initial_state) and np.array_equal(inputs,input_copy)
        target=directory/(label+'.npz')
        np.savez_compressed(target,value=value)
        values[label]=value
        report['runs'].append(dict(label=label,seconds=time.perf_counter()-begin,endpoint=dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest())))
        report['new_ocean_steps']+=360
        save()

    run('ordinary_first')
    run('ordinary_second')
    repeatable=compare('ordinary_first','ordinary_second')
    compare('archived','ordinary_first')
    original_step=ocean.prepared._compiled_step
    retained=[]
    steps=0
    def retaining_step(*args,**kwargs):
        global steps
        result=original_step(*args,**kwargs)
        steps+=1
        if steps%30==0:
            retained.append(result[0])
        return result
    ocean.prepared._compiled_step=retaining_step
    try:
        run('retained_monthly')
    finally:
        ocean.prepared._compiled_step=original_step
    assert steps==360 and len(retained)==12
    retained_equal=compare('ordinary_second','retained_monthly')
    report['monthly_observations']=[np.asarray(ocean.observe(carry)).tolist() for carry in retained]
    report['observable_indices']=dict(heat=ocean.heat_index,acc=ocean.acc_index,amoc=ocean.amoc_index)
    assert np.isfinite(report['monthly_observations']).all()
    report.update(status='measured',phase='complete',ordinary_repeatable=repeatable,monthly_retention_matches_ordinary=retained_equal,monthly_instrumentation_verified=bool(repeatable and retained_equal))
    assert 'veros.core.external.solvers.petsc_jax' not in sys.modules
    save()
except Exception:
    report.update(status='error',error=traceback.format_exc())
    save()
    raise
