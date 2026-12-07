"""Check fixed-point history consistency near the native arithmetic residual floor."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax.numpy as jnp
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.grid_reference import refined_horizontal_origins
from benchmarks.ad_demos.__main__ import write_result
from veros.ocean_response import OceanMap
from veros.core.momentum import vertical_velocity_kernel
from veros.routines import tracing_context

root=Path(__file__).parent;output=root/'aligned-fine-equilibrium-continuity.json';assert not output.exists()
started=time.perf_counter()
def reference(path):return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
parent=root/'aligned-fine-equilibrium-correction.json';prior=json.loads(parent.read_text())
snapshot=Path(prior['state_snapshot']['path']);assert reference(snapshot)['sha256']==prior['state_snapshot']['sha256']
with np.load(snapshot)as data:state,inputs=data['state'],data['inputs']
config=prior['config']
report=dict(status='running',config=config,parent=reference(parent),producer=reference(Path(__file__)),
    provenance=collect(config,source_directory=root/(output.stem+'-sources')),candidates=[],new_ocean_operator_calls=0,
    scope='Reconstruct the diagnostic vertical velocity from the current horizontal velocities in all time slots, optionally enforcing fixed-point history consistency. Every candidate is tested against the full unmodified native map with its original state tolerance; no stability or sensitivity is inferred.')
def save():report.update(seconds=time.perf_counter()-started);write_result(output,report)
save()
try:
    ocean=ResearchOcean(config,CASES['closure_equilibrium']);settings=dict(ocean.sim.state.settings.items())
    settings.update(nx=16,ny=20,nz=8,dt_tracer=10800.,dt_mom=150.,**refined_horizontal_origins(ocean.initial.variables,ocean.sim.state.settings,2))
    fine=type(ocean.sim)(override=settings);fine.setup()
    prepared=fine.prepare_integrator(record_diagnostics=(),checkpoint=True)
    adapter=OceanMap(prepared,{},lambda c:jnp.zeros(1))
    mapped=np.asarray(adapter.mapping(state,inputs));report['new_ocean_operator_calls']+=1
    report['initial_residual']=float(np.max(abs(mapped-state)))
    layout=json.loads((root/'fine-mode-layout/products.json').read_text())['fields']
    tendency={'du','dv','dtemp','dsalt','dHd'}
    best=report['initial_residual'];selected=None
    for policy in ('continuity','current_continuity','mean_continuity','fresh_tendencies_continuity'):
        point=state.copy()
        for row in layout:
            if policy == 'continuity':break
            field=point[row['offset']:row['offset']+row['size']].reshape(-1,3)
            if policy=='current_continuity':value=field[:,0].copy()
            elif policy=='mean_continuity':value=field.mean(axis=1)
            elif row['name'] in tendency:
                value=mapped[row['offset']:row['offset']+row['size']].reshape(-1,3)[:,1]
            else:value=field.mean(axis=1)
            field[:]=value[:,None]
        carry,parameters=adapter.construct(point,inputs)
        shell=prepared._make_state(carry.variables,parameters)
        with tracing_context(),shell.variables.unlock():
            original_index=shell.variables.taup1
            for index in range(3):
                shell.variables.taup1=jnp.asarray(index,original_index.dtype)
                shell.variables.update(vertical_velocity_kernel(shell))
            shell.variables.taup1=original_index
        point=np.asarray(adapter.state.pack(carry._replace(variables=shell.variables)))
        image=np.asarray(adapter.mapping(point,inputs));report['new_ocean_operator_calls']+=1
        residual=float(np.max(abs(image-point)))
        index=int(np.argmax(abs(image-point)))
        field=next(r['name']for r in layout if r['offset']<=index<r['offset']+r['size'])
        entry=dict(policy=policy,residual=residual,maximum_state_change=float(np.max(abs(point-state))),limiting_field=field)
        report['candidates'].append(entry)
        target=root/f'aligned-fine-equilibrium-continuity-{policy}.npz'
        np.savez_compressed(target,state=point,inputs=inputs,mapped_state=image);entry['snapshot']=reference(target)
        if residual<best:best,selected=residual,entry
        save()
    report.update(status='measured',root_converged=best<1e-12,residual=best,selected=selected)
except Exception as error:
    import traceback
    report.update(status='error',error=dict(type=type(error).__name__,message=str(error)),traceback=traceback.format_exc());save();raise
save();print({k:v for k,v in report.items()if k in ('status','seconds','root_converged','residual','candidates')})
