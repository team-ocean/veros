"""Continue a retained native warm start before rebuilding corrected stability evidence."""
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
from benchmarks.ad_demos.grid_reference import refined_horizontal_origins,horizontal_alignment_residual
from benchmarks.ad_demos.__main__ import write_result
from veros.ocean_response import OceanMap,canonical

root=Path(__file__).parent
output=root/'aligned-fine-equilibrium-root.json'
assert not output.exists()
started=time.perf_counter()
def reference(path):
    return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(record):
    p=Path(record['path']);assert reference(p)['sha256']==record['sha256'];return p
parent=root/'aligned-fine-equilibrium-relaxation.json'
prior=json.loads(parent.read_text())
assert prior['status']=='measured'
with np.load(checked(prior['relaxation_checkpoint']))as data:
    state,inputs=data['state'],data['inputs']
old=json.loads((root/'fine-sparse-current-verification/products.json').read_text())
with np.load(checked(old['snapshot']))as data:
    old_vectors,old_images=data['full_vectors'],data['full_images']
report=dict(status='running',phase='setup',config=prior['config'],parent=reference(parent),
    producer=reference(Path(__file__)),provenance=collect(prior['config'],source_directory=root/(output.stem+'-sources')),
    stages=[],mode_checks=[],new_newton_solves=0,forward_steps=0,new_ocean_operator_calls=0,
    scope='Continuation of retained corrected-domain native forward relaxation within the original 20000-step fine-state budget. Full native state residual is checked independently. Saved-mode probes do not establish complete stability coverage, implicit sensitivity or end-to-end closure acceptance.')

def save():
    report['seconds']=time.perf_counter()-started
    write_result(output,report)

save()
try:
    ocean=ResearchOcean(prior['config'],CASES['closure_equilibrium'])
    settings=dict(ocean.sim.state.settings.items())
    settings.update(nx=16,ny=20,nz=8,dt_tracer=10800.,dt_mom=150.,
                    **refined_horizontal_origins(ocean.initial.variables,ocean.sim.state.settings,2))
    fine=type(ocean.sim)(override=settings);fine.setup()
    prepared=fine.prepare_integrator(record_diagnostics=(),checkpoint=True)
    initial=canonical(prepared,prepared.pack(fine.state))
    alignment=float(horizontal_alignment_residual(ocean.initial.variables,initial.variables,refinement=2,coord_degree=False,metres_per_degree=settings['degtom']))
    assert alignment<=1e-10
    adapter=OceanMap(prepared,{},lambda c:jnp.zeros(1))
    np.testing.assert_array_equal(adapter.inputs.pack((initial,{})),inputs)
    mapped=np.asarray(adapter.mapping(state,inputs))
    report['new_ocean_operator_calls']+=1
    report['initial_residual']=float(np.max(abs(mapped-state)))
    np.testing.assert_allclose(report['initial_residual'],prior['final_root_residual'],rtol=1e-5,atol=1e-12)
    prior_steps=sum(stage['steps']for stage in prior['relaxation'])
    for steps in (1024,2048,4096):
        report['phase']='forward_relaxation';save()
        carry,parameters=adapter.construct(state,inputs)
        carry,_=prepared.advance(carry,n_steps=steps,parameters=parameters,final_only=True)
        prepared.check_status(carry)
        state=np.asarray(adapter.state.pack(adapter.normalize(carry,initial)))
        mapped=np.asarray(adapter.mapping(state,inputs))
        report['forward_steps']+=steps
        report['new_ocean_operator_calls']+=steps+1
        residual=float(np.max(abs(mapped-state)))
        target=root/f'aligned-fine-equilibrium-root-stage-{report["forward_steps"]}.npz'
        np.savez_compressed(target,state=state,inputs=inputs,mapped_state=mapped)
        report['stages'].append(dict(steps=steps,residual=residual,snapshot=reference(target)))
        save()
        if residual<1e-12:break
    report['total_forward_steps_with_parent']=prior_steps+report['forward_steps']
    assert report['total_forward_steps_with_parent']<=20000
    report['root_converged']=residual<1e-12
    report['residual']=residual
    report['state_snapshot']=report['stages'][-1]['snapshot']
    report['phase']='operator_reuse';save()
    zero=jnp.zeros_like(inputs)
    for index in (0,1):
        vector=old_vectors[index]
        image=np.asarray(adapter.product(state,inputs,vector.real,zero))+1j*np.asarray(adapter.product(state,inputs,vector.imag,zero))
        report['new_ocean_operator_calls']+=2
        report['mode_checks'].append(dict(index=index,relative_operator_change=float(np.linalg.norm(image-old_images[index])/np.linalg.norm(old_images[index]))))
        save()
    report.update(status='measured',phase='complete')
except Exception as error:
    import traceback
    report.update(status='error',error=dict(type=type(error).__name__,message=str(error)),traceback=traceback.format_exc())
    save();raise
save()
print({k:v for k,v in report.items()if k in ('status','seconds','residual','root_converged','total_forward_steps_with_parent','mode_checks')})
