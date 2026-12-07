"""Measure monthly forward sampling after the saved twentieth annual endpoint."""
from pathlib import Path
import hashlib
import json
import os
import time
import sys
import traceback

root = Path(__file__).resolve().parent
paths = [root/name for name in ('global-seasonal-forward-preparation-gpu/result.json','global-seasonal-prepared-product-audit-gpu/result.json')]
preparation,audit = [json.loads(path.read_text()) for path in paths]
assert preparation['status']==audit['status']=='measured'
compatibility_path=root/'current-global-source-compatibility.json'
compatibility=json.loads(compatibility_path.read_text())
for record in compatibility['sources']:
    assert hashlib.sha256(Path(record['path']).read_bytes()).hexdigest()==record['after_sha256'],record['path']
deterministic_path=root/'global-forward-determinism-deterministic/result.json'
deterministic=json.loads(deterministic_path.read_text())
assert deterministic['status']=='measured' and deterministic['annual_repeatable']
paths.extend((compatibility_path,deterministic_path,root/'global-seasonal-monthly-stationarity-gpu/result.json'))
assert 'xla_gpu_deterministic_ops' not in os.environ.get('XLA_FLAGS','')
os.environ['XLA_FLAGS']=os.environ.get('XLA_FLAGS','')+' --xla_gpu_deterministic_ops=true'
os.environ.update(JAX_PLATFORMS='cuda,cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',JAX_COMPILATION_CACHE_DIR='.cache/optimization-debug/resume/jax-gpu')
from benchmarks.ad_demos.baseline import configure
configure('gpu')
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.feasibility import sampling_summary
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros.adjustment import ImplicitResponse
from veros.ocean_response import OceanMap
import veros.checkpointing as checkpointing

directory = root/'global-seasonal-monthly-deterministic-gpu'
assert not directory.exists()
directory.mkdir()
output = directory/'result.json'
started = time.perf_counter()
config = dict(preparation['config'],artifact_directory=str(directory),execution_variant='deterministic',xla_flags=os.environ['XLA_FLAGS'])
report = dict(status='running',config=config,producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),parents=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths],provenance=collect(config,source_directory=directory/'sources'),years=[],new_ocean_steps=0,maximum_year=50,starting_year=20,completed_case=False,invariant_distribution_validated=False,scope='Thirty ordinary native annual maps with twelve monthly observations each, starting from the preserved twentieth-year endpoint. Use the explicit process-local deterministic-XLA variant, and first require bitwise agreement with its saved uninstrumented twenty-to-twenty-one annual map. Preserve the nondeterministic baseline failures; no production defaults change. Report same-phase full-state residuals and finite-window observation drift, annual blocking and descriptive autocorrelation. One continuing trajectory is not independent attractor sampling. Passing a drift screen cannot establish stationarity, an invariant distribution, stability or statistical derivatives.')

def save():
    report['seconds']=time.perf_counter()-started
    write_result(output,report)

def reject(*args,**kwargs):
    raise AssertionError('Forward sampling must not execute an implicit solve, tangent, adjoint or checkpoint storage')

ImplicitResponse.__init__=checkpointing.CheckpointStore.__init__=reject
save()
try:
    ocean=ResearchOcean(config,CASES['geometry_seasonal'])
    from veros import runtime_settings
    for name,expected in compatibility['runtime_requirements'].items():assert getattr(runtime_settings,name)==expected,name
    assert 'veros.core.external.solvers.petsc_jax' not in sys.modules
    report['model_settings']=dict(ocean.sim.state.settings.items())
    report['observable_indices']=dict(heat=ocean.heat_index,acc=ocean.acc_index,amoc=ocean.amoc_index)
    _,parameters=ocean.controls(jnp.zeros(16,dtype=jnp.float64))
    model=OceanMap(ocean.prepared,parameters,ocean.observe,period_steps=360,phases=tuple(i/12 for i in range(12)),ram_checkpoints=4)
    model.product=model.transpose=model.observation_product=model.observation_transpose=reject
    checkpoint=preparation['years'][-1]['packed_state']
    assert hashlib.sha256(Path(checkpoint['path']).read_bytes()).hexdigest()==checkpoint['sha256']
    with np.load(checkpoint['path']) as data: state=data['state']
    native_path=root/'global-seasonal-prepared-product-audit-gpu/native-product.npz'
    assert hashlib.sha256(native_path.read_bytes()).hexdigest()==audit['native_product']['sha256']
    report['uninstrumented_map']=audit['native_product']
    with np.load(native_path) as data:
        assert np.array_equal(state,data['state'])
        inputs=data['inputs']
    endpoint=next(row['endpoints'] for row in deterministic['samples'] if row['horizon']==360)
    assert hashlib.sha256(Path(endpoint['path']).read_bytes()).hexdigest()==endpoint['sha256']
    report['deterministic_uninstrumented_map']=endpoint
    with np.load(endpoint['path']) as data:
        assert np.array_equal(data['first'],data['second'])
        expected=data['first']
    native_advance=model.advance
    current_samples=[]
    def observed_advance(carry,parameters,steps):
        assert steps==360
        for month in range(1,13):
            carry=native_advance(carry,parameters,30)
            current_samples.append(np.asarray(ocean.observe(carry)))
            report['new_ocean_steps']+=30
        return carry
    model.advance=observed_advance
    for year in range(21,51):
        report['phase']=f'year_{year}'
        save()
        current_samples=[]
        begin=time.perf_counter()
        mapped=np.asarray(model.mapping(state,inputs))
        assert np.isfinite(mapped).all() and np.isfinite(current_samples).all()
        if year==21:
            report['instrumentation_endpoint_bitwise_equal']=bool(np.array_equal(mapped,expected))
            report['instrumentation_endpoint_maximum_error']=float(np.max(abs(mapped-expected)))
            save()
            assert report['instrumentation_endpoint_bitwise_equal']
        row=dict(year=year,full_state_residual=float(np.max(abs(mapped-state))),monthly_observations=np.asarray(current_samples).tolist(),seconds=time.perf_counter()-begin)
        report['years'].append(row)
        state=mapped
        if year in (30,40,50):
            target=directory/f'year-{year}.npz'
            np.savez_compressed(target,state=state,inputs=inputs)
            row['packed_state']=dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        save()
    report['observables']={}
    for name,index in (('heat',ocean.heat_index),('acc',ocean.acc_index),('amoc',ocean.amoc_index)):
        monthly=np.array([row['monthly_observations'] for row in report['years']])[:,:,index]
        annual=monthly.mean(axis=1)
        early,late=[sampling_summary(part) for part in np.split(annual,2)]
        error=float(np.hypot(early['standard_error'],late['standard_error']))
        drift=float(late['mean']-early['mean'])
        report['observables'][name]=dict(monthly=monthly.tolist(),annual=annual.tolist(),phase_means=monthly.mean(axis=0).tolist(),annual_summary=sampling_summary(annual),deseasonalized_monthly_summary=sampling_summary((monthly-monthly.mean(axis=0)).ravel()),first_fifteen_years=early,last_fifteen_years=late,split_drift=drift,split_block_standard_error=error,drift_screen_passed=bool(abs(drift)<=3*error),scope='Finite-window descriptive screen; block errors and effective sample sizes are conditional on approximately stationary sampling, not a proof of it.')
    assert 'veros.core.external.solvers.petsc_jax' not in sys.modules
    report.update(status='measured',phase='complete',drift_screen_passed=all(row['drift_screen_passed'] for row in report['observables'].values()))
    save()
except Exception:
    report.update(status='error',error=traceback.format_exc())
    save()
    raise
