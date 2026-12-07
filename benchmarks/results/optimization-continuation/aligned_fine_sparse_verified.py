"""Finish native verification of retained corrected-domain assembly products."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from scipy import sparse
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax.numpy as jnp
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.grid_reference import refined_horizontal_origins
from benchmarks.ad_demos.__main__ import write_result
from veros.ocean_response import OceanMap
from fine_sparse_coordinates import build

root=Path(__file__).parent;directory=root/'aligned-fine-sparse-verified';directory.mkdir(exist_ok=True)
output=directory/'products.json';assert not output.exists()
started=time.perf_counter()
def reference(path):return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(record):
    p=Path(record['path']);assert reference(p)['sha256']==record['sha256'];return p
parent=root/'aligned-fine-sparse-jacobian/products.json';prior=json.loads(parent.read_text())
assert json.loads((root/'aligned-fine-sparse-jacobian-guard.json').read_text())['status']=='error'
assert prior['phase']=='native_holdouts' and prior['color_calls']==832 and prior['native_vjp_calls']==321
assert all(c['relative_error']<1e-10 for c in prior['holdouts'][:3])
assert np.isnan(prior['holdouts'][3]['relative_error']) and prior['holdouts'][3]['maximum_absolute_error']==0
with np.load(checked(prior['snapshot']))as data:state,inputs=data['state'],data['inputs']
native=json.loads((root/'fine-sparse-current-verification/products.json').read_text())
with np.load(checked(native['snapshot']))as data:vectors=data['full_vectors']
assert np.linalg.norm(vectors[0].imag)==0 and np.linalg.norm(vectors[1].imag)>0
config=json.loads(checked(prior['parent']).read_text())['config']
report=dict(status='running',phase='setup',config=config,producer=reference(Path(__file__)),parent=reference(parent),
    provenance=collect(config,source_directory=directory/'sources'),holdouts=[],new_ocean_operator_calls=0,
    retained_assembly=dict(color_calls=832,native_vjp_calls=321),
    completion_reason='The terminal parent divided the zero imaginary component of a real mode by its zero norm. Its stored matrices are verified here against fresh nonzero native products; the failed parent remains unchanged.',
    root_gate_passed=False)
def save():
    report['seconds']=time.perf_counter()-started;write_result(output,report)
save()
try:
    for name,digest in prior['provenance']['source_sha256'].items():
        if name.startswith('veros/'):
            assert report['provenance']['source_sha256'][name]==digest
    ocean=ResearchOcean(config,CASES['closure_equilibrium'])
    settings=dict(ocean.sim.state.settings.items())
    settings.update(nx=16,ny=20,nz=8,dt_tracer=10800.,dt_mom=150.,**refined_horizontal_origins(ocean.initial.variables,ocean.sim.state.settings,2))
    fine=type(ocean.sim)(override=settings);fine.setup()
    prepared=fine.prepare_integrator(record_diagnostics=(),checkpoint=True)
    adapter=OceanMap(prepared,{},lambda c:jnp.zeros(1));zero=jnp.zeros_like(inputs)
    layout=json.loads(checked(prior['layout_parent']).read_text())
    with np.load(checked(layout['layout_snapshot']))as data:arrays={name:data[name]for name in data.files}
    core,embed,lift,kinematic_error,embedding=build(layout,arrays)
    local=sparse.load_npz(checked(prior['local_matrix']));insertion=sparse.load_npz(checked(prior['pressure_insertion']))
    with np.load(checked(prior['pressure_rows']))as data:pressure=data['rows']
    report['root_residual']=float(np.max(abs(np.asarray(adapter.mapping(state,inputs))-state)))
    report['new_ocean_operator_calls']+=1
    rng=np.random.default_rng(1716)
    report['phase']='native_holdouts';save()
    for name,tangent in [('random0',rng.normal(size=core.size)),('random1',rng.normal(size=core.size)),
                         ('real_mode',vectors[0,core].real),('complex_real',vectors[1,core].real),('complex_imag',vectors[1,core].imag)]:
        assert np.linalg.norm(tangent)>0
        measured=np.asarray(adapter.product(state,inputs,embed(tangent),zero))[core]
        report['new_ocean_operator_calls']+=1
        expected=local@tangent+insertion@(pressure@tangent)
        error=float(np.linalg.norm(expected-measured)/np.linalg.norm(measured))
        report['holdouts'].append(dict(name=name,relative_error=error));save();assert error<1e-10
    weights=rng.normal(size=core.size);seed=np.zeros(state.size);seed[core]=weights
    measured=np.asarray(embedding.T@np.asarray(adapter.transpose(state,inputs,seed)[0]))
    report['new_ocean_operator_calls']+=1
    expected=local.T@weights+pressure.T@(insertion.T@weights)
    report['transpose_relative_error']=float(np.linalg.norm(measured-expected)/np.linalg.norm(measured))
    assert report['transpose_relative_error']<1e-10
    target=directory/'layout.npz'
    np.savez_compressed(target,state=state,inputs=inputs,core=core,full_candidate=vectors[1])
    report.update(status='passed',phase='complete',layout_snapshot=reference(target),
                  local_matrix=prior['local_matrix'],pressure_insertion=prior['pressure_insertion'],pressure_rows=prior['pressure_rows'],
                  reduced_dimension=core.size,local_nonzeros=local.nnz,
                  scope='Fresh corrected-domain sparse-plus-pressure native JVP and transpose verification using retained colored assembly. The near-root state still needs the original nonlinear gate; no branch stability, dominant spectrum, implicit sensitivity or full closure acceptance is certified.')
except Exception as error:
    import traceback
    report.update(status='error',error=dict(type=type(error).__name__,message=str(error)),traceback=traceback.format_exc());save();raise
save()
print({k:v for k,v in report.items()if k in ('status','seconds','holdouts','transpose_relative_error','root_residual')})
