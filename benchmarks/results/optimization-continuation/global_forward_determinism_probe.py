"""Localize native forward variability and test an explicit deterministic XLA variant."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import traceback

variant=os.environ['VEROS_FORWARD_DETERMINISM_PROBE']
assert variant in ('baseline','deterministic')
root=Path(__file__).resolve().parent
compatibility_path=root/'current-global-source-compatibility.json'
compatibility=json.loads(compatibility_path.read_text())
for record in compatibility['sources']:
    assert hashlib.sha256(Path(record['path']).read_bytes()).hexdigest()==record['after_sha256'],record['path']
parent_path=root/'global-annual-forward-reproducibility-gpu/result.json'
parent=json.loads(parent_path.read_text())
assert parent['status']=='measured' and not parent['ordinary_repeatable']
os.environ.update(JAX_PLATFORMS='cuda,cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',JAX_COMPILATION_CACHE_DIR='.cache/optimization-debug/resume/jax-gpu')
prior_flags=os.environ.get('XLA_FLAGS','')
assert 'xla_gpu_deterministic_ops' not in prior_flags
if variant=='deterministic':
    os.environ['XLA_FLAGS']=prior_flags+' --xla_gpu_deterministic_ops=true'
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

directory=root/('global-forward-determinism-'+variant)
assert not directory.exists()
directory.mkdir()
output=directory/'result.json'
started=time.perf_counter()
config=dict(parent['config'],artifact_directory=str(directory),execution_variant=variant,xla_flags=os.environ.get('XLA_FLAGS',''))
entrypoint=root/('global_forward_determinism_'+variant+'.py')
report=dict(status='running',config=config,producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),entrypoint=dict(path=str(entrypoint),sha256=hashlib.sha256(entrypoint.read_bytes()).hexdigest()),parents=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in (parent_path,compatibility_path)],provenance=collect(config,source_directory=directory/'sources'),samples=[],completed_case=False,new_ocean_steps=0,scope='Repeat the native map from the exact saved twentieth-year state. Baseline mode stops at the first differing horizon among 1 through 360 steps. The process-local xla_gpu_deterministic_ops=true variant checks one step and a full annual map twice. Record every packed-field discrepancy and all XLA flags. No production default, derivative gate, physical policy, invariant distribution or matrix-case acceptance changes.')

def save():
    report['seconds']=time.perf_counter()-started
    write_result(output,report)

def reject(*args,**kwargs):
    raise AssertionError('Forward determinism probe must not execute an implicit solve, AD or checkpoint storage')

ImplicitResponse.__init__=checkpointing.CheckpointStore.__init__=reject
save()
try:
    ocean=ResearchOcean(config,CASES['geometry_seasonal'])
    for name,expected in compatibility['runtime_requirements'].items():assert getattr(runtime_settings,name)==expected,name
    assert 'veros.core.external.solvers.petsc_jax' not in sys.modules
    _,parameters=ocean.controls(jnp.zeros(16,dtype=jnp.float64))
    model=OceanMap(ocean.prepared,parameters,ocean.observe,period_steps=360,phases=(),ram_checkpoints=4)
    model.product=model.transpose=model.observation_product=model.observation_transpose=reject
    audit=json.loads((root/'global-seasonal-prepared-product-audit-gpu/result.json').read_text())
    ref=audit['native_product'];assert hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()==ref['sha256']
    with np.load(ref['path']) as data:state,inputs=data['state'],data['inputs']
    assert model.state.size==state.size==2332800
    original_state,original_inputs=state.copy(),inputs.copy()
    horizons=(1,2,4,8,16,32,64,128,256,360) if variant=='baseline' else (1,360)
    for horizon in horizons:
        report['phase']=f'horizon_{horizon}';save()
        model.period_steps=horizon
        values=[]
        for repeat in range(2):
            values.append(np.asarray(model.mapping(state,inputs)))
            assert np.isfinite(values[-1]).all()
            assert np.array_equal(state,original_state) and np.array_equal(inputs,original_inputs)
            report['new_ocean_steps']+=horizon
        target=directory/f'horizon-{horizon}.npz'
        np.savez_compressed(target,first=values[0],second=values[1])
        row=dict(horizon=horizon,bitwise_equal=bool(np.array_equal(*values)),maximum_scaled_error=float(np.max(abs(values[0]-values[1]))),fields=[],endpoints=dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
        offset=0
        for name,indices,scale in model.state.fields:
            count=len(indices);difference=values[0][offset:offset+count]-values[1][offset:offset+count]
            row['fields'].append(dict(field=name,maximum_scaled_error=float(np.max(abs(difference))),maximum_physical_error=float(np.max(abs(difference)))*scale,different_coordinates=int(np.count_nonzero(difference))))
            offset+=count
        assert offset==state.size
        report['samples'].append(row);save()
        if not row['bitwise_equal']:break
    report.update(status='measured',phase='complete',all_tested_horizons_repeatable=all(row['bitwise_equal'] for row in report['samples']),annual_repeatable=any(row['horizon']==360 and row['bitwise_equal'] for row in report['samples']))
    assert 'veros.core.external.solvers.petsc_jax' not in sys.modules
    save()
except Exception:
    report.update(status='error',error=traceback.format_exc());save();raise
