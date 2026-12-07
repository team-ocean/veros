"""Use the retained inverse as a checked approximate Newton correction."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from scipy import sparse,linalg
from scipy.sparse.linalg import splu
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

root=Path(__file__).parent
output=root/'aligned-fine-equilibrium-fresh-inverse.json'
assert not output.exists()
started=time.perf_counter()
def reference(path):return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(record):
    p=Path(record['path']);assert reference(p)['sha256']==record['sha256'];return p
parent=root/'aligned-fine-equilibrium-correction.json';prior=json.loads(parent.read_text())
assert prior['status']=='measured'
with np.load(checked(prior['state_snapshot']))as data:state,inputs=data['state'],data['inputs']
report=dict(status='running',phase='setup',config=prior['config'],parent=reference(parent),producer=reference(Path(__file__)),
            provenance=collect(prior['config'],source_directory=root/(output.stem+'-sources')),
            new_ocean_operator_calls=0,iterations=[],scope='Bounded Newton corrections using the fresh corrected-domain sparse-plus-pressure inverse. Every linear correction and accepted state is checked against the current full native map. No spectrum or sensitivity certificate is inferred from state convergence alone.')
def save():
    report['seconds']=time.perf_counter()-started;write_result(output,report)
save()
try:
    ocean=ResearchOcean(prior['config'],CASES['closure_equilibrium'])
    settings=dict(ocean.sim.state.settings.items())
    settings.update(nx=16,ny=20,nz=8,dt_tracer=10800.,dt_mom=150.,**refined_horizontal_origins(ocean.initial.variables,ocean.sim.state.settings,2))
    fine=type(ocean.sim)(override=settings);fine.setup()
    prepared=fine.prepare_integrator(record_diagnostics=(),checkpoint=True)
    adapter=OceanMap(prepared,{},lambda c:jnp.zeros(1));zero=jnp.zeros_like(inputs)
    layout=json.loads((root/'fine-mode-layout/products.json').read_text())
    with np.load(checked(layout['layout_snapshot']))as data:arrays={name:data[name]for name in data.files}
    core,embed,lift,kinematic_error,_=build(layout,arrays)
    matrix_parent=root/'aligned-fine-sparse-verified/products.json'
    matrix=json.loads(matrix_parent.read_text())
    assert matrix['status']=='passed'
    report['matrix_parent']=reference(matrix_parent)
    local=sparse.load_npz(checked(matrix['local_matrix']))
    insertion=sparse.load_npz(checked(matrix['pressure_insertion']))
    with np.load(checked(matrix['pressure_rows']))as data:pressure=data['rows']
    factor=splu((sparse.eye(core.size)-local).tocsc())
    images=factor.solve(insertion.toarray(order='F'))
    schur_factor,pivots=linalg.lu_factor(np.eye(pressure.shape[0])-pressure@images)
    fields={r['name']:r for r in layout['fields']}
    def part(v,name):
        row=fields[name];return v[row['offset']:row['offset']+row['size']].reshape(-1,3)
    def native(v):
        report['new_ocean_operator_calls']+=1
        return np.asarray(adapter.product(state,inputs,v,zero))
    def reduced(rhs):
        base=factor.solve(rhs)
        return base+images@linalg.lu_solve((schur_factor,pivots),pressure@base)
    def solve(rhs):
        first=native(rhs);second=native(first);third=native(second)
        y=embed(reduced(third[core]))
        for name in ('temp','salt','u','v'):
            data=part(y,name);c=part(third,name)
            data[:,1]=c[:,1]+data[:,0];data[:,2]=c[:,2]+data[:,1]
        for name in ('du','dv','dtemp','dsalt'):
            data=part(y,name);c=part(third,name)
            data[:,2]=c[:,2]+data[:,1];data[:,0]=c[:,0]+data[:,2]
        data=part(y,'w');c=part(third,'w')
        data[:,0]+=kinematic_error(third);data[:,1]=c[:,1]+data[:,0];data[:,2]=c[:,2]+data[:,1]
        data=part(y,'psi');c=part(third,'psi')
        data[:,1]=c[:,1]+data[:,0]-np.mean(data[:,0]);data[:,2]=c[:,2]+data[:,1]-np.mean(data[:,1])
        provisional=native(y);data=part(y,'dHd');c=part(third,'dHd')
        data[:,1]=c[:,1]+part(provisional,'dHd')[:,1];data[:,2]=c[:,2]+data[:,1];data[:,0]=c[:,0]+data[:,2]
        return rhs+first+second+y
    def residual(x):
        report['new_ocean_operator_calls']+=1
        return np.asarray(adapter.mapping(x,inputs))-x
    r=residual(state);norm=float(np.max(abs(r)))
    report['initial_residual']=norm;report['phase']='corrections';save()
    for iteration in range(6):
        if norm<1e-12:break
        step=solve(r)
        linear_error=float(np.max(abs(step-native(step)-r))/max(float(np.max(abs(r))),1e-30))
        row=dict(iteration=iteration,initial_residual=norm,linear_residual=linear_error,trials=[])
        report['iterations'].append(row);save()
        if not np.isfinite(linear_error) or linear_error>=0.1:break
        accepted=False
        for power in range(8):
            trial=state+(0.5**power)*step
            trial_r=residual(trial);trial_norm=float(np.max(abs(trial_r)))
            row['trials'].append(dict(scale=0.5**power,residual=trial_norm));save()
            if trial_norm<norm:
                state,r,norm=trial,trial_r,trial_norm;accepted=True;break
        if not accepted:break
        target=root/f'aligned-fine-equilibrium-fresh-inverse-stage-{iteration}.npz'
        np.savez_compressed(target,state=state,inputs=inputs,mapped_state=state+r)
        row['snapshot']=reference(target);report['state_snapshot']=row['snapshot'];save()
    report.update(status='measured',phase='complete',root_converged=norm<1e-12,residual=norm)
except Exception as error:
    import traceback
    report.update(status='error',error=dict(type=type(error).__name__,message=str(error)),traceback=traceback.format_exc());save();raise
save()
print({k:v for k,v in report.items()if k in ('status','seconds','initial_residual','residual','root_converged','new_ocean_operator_calls','iterations')})
