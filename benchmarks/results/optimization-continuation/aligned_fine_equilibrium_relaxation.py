"""Measure saved-root reuse on the corrected physical fine domain before new solves."""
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
output=root/'aligned-fine-equilibrium-relaxation.json'
assert not output.exists()
started=time.perf_counter()
parent=root/'fine-sparse-current-verification/products.json'
prior=json.loads(parent.read_text())
assert prior['status']=='passed'
source=Path(prior['snapshot']['path'])
assert hashlib.sha256(source.read_bytes()).hexdigest()==prior['snapshot']['sha256']
with np.load(source) as data:
    old_state,old_inputs=data['state'],data['inputs']
    old_vectors,old_images=data['full_vectors'],data['full_images']
config=json.loads((root/'closure-equilibrium-current/result.json').read_text())['config']
report=dict(status='running',phase='setup',config=config,
            producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
            parent=dict(path=str(parent.resolve()),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
            root_snapshot=prior['snapshot'],new_ocean_operator_calls=0,new_root_solves=0,
            provenance=collect(config,source_directory=root/(output.stem+'-sources')),
            scope='Bounded native forward relaxation from the saved root on the corrected Cartesian refined domain; checkpoints retain work after every stage. Mode probes diagnose operator reuse and do not establish stability, sensitivity or full corrected closure acceptance.')

def save():
    report['seconds']=time.perf_counter()-started
    write_result(output,report)

save()
try:
    ocean=ResearchOcean(config,CASES['closure_equilibrium'])
    settings=dict(ocean.sim.state.settings.items())
    settings.update(nx=16,ny=20,nz=8,dt_tracer=10800.,dt_mom=150.,
                    **refined_horizontal_origins(ocean.initial.variables,ocean.sim.state.settings,2))
    fine=type(ocean.sim)(override=settings)
    fine.setup()
    prepared=fine.prepare_integrator(record_diagnostics=(),checkpoint=True)
    initial=canonical(prepared,prepared.pack(fine.state))
    alignment=float(horizontal_alignment_residual(ocean.initial.variables,initial.variables,refinement=2,coord_degree=False,metres_per_degree=settings['degtom']))
    assert alignment<=1e-10
    adapter=OceanMap(prepared,{},lambda c:jnp.zeros(1))
    assert adapter.state.size==old_state.size==76032
    report.update(phase='saved_root',horizontal_alignment_relative_error=alignment,
                  fine_origins={name:settings[name] for name in ('x_origin','y_origin')})
    save()
    legacy=np.asarray(adapter.mapping(old_state,old_inputs))
    report['new_ocean_operator_calls']+=1
    report['legacy_root_residual']=float(np.max(abs(legacy-old_state)))
    assert report['legacy_root_residual']<1e-11
    inputs=adapter.inputs.pack((initial,{}))
    corrected=np.asarray(adapter.mapping(old_state,inputs))
    report['new_ocean_operator_calls']+=1
    report['corrected_root_residual']=float(np.max(abs(corrected-old_state)))
    report['corrected_mapping_difference']=float(np.max(abs(corrected-legacy)))
    report['old_root_is_corrected_root']=report['corrected_root_residual']<1e-12
    report['relaxation']=[]
    for steps in (8,32,128,512,2048):
        report['phase']='forward_relaxation'
        save()
        current,parameters=adapter.construct(old_state,inputs)
        current,_=prepared.advance(current,n_steps=steps,parameters=parameters,final_only=True)
        prepared.check_status(current)
        old_state=np.asarray(adapter.state.pack(adapter.normalize(current,initial)))
        mapped=np.asarray(adapter.mapping(old_state,inputs))
        report['new_ocean_operator_calls']+=steps+1
        residual=float(np.max(abs(mapped-old_state)))
        report['relaxation'].append(dict(steps=steps,root_residual=residual))
        checkpoint=root/'aligned-fine-equilibrium-relaxation-checkpoint.npz'
        np.savez_compressed(checkpoint,state=old_state,inputs=np.asarray(inputs))
        report['relaxation_checkpoint']=dict(path=str(checkpoint.resolve()),sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        save()
        if residual<1e-12:break
    report['final_root_residual']=residual
    report['old_root_is_corrected_root']=False
    report['corrected_root_converged']=residual<1e-12
    report['mode_checks']=[]
    report['phase']='operator_reuse'
    save()
    zero=jnp.zeros_like(inputs)
    for index in (0,1):
        vector=old_vectors[index]
        real=np.asarray(adapter.product(old_state,inputs,vector.real,zero))
        imag=np.asarray(adapter.product(old_state,inputs,vector.imag,zero))
        report['new_ocean_operator_calls']+=2
        image=real+1j*imag
        error=float(np.linalg.norm(image-old_images[index])/np.linalg.norm(old_images[index]))
        report['mode_checks'].append(dict(index=index,relative_operator_change=error))
        save()
    snapshot=root/'aligned-fine-equilibrium-relaxed-state.npz'
    np.savez_compressed(snapshot,state=old_state,inputs=np.asarray(inputs),mapped_state=corrected)
    report['warm_start']=dict(path=str(snapshot.resolve()),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest())
    report.update(status='measured',phase='complete')
except Exception as error:
    import traceback
    report.update(status='error',error=dict(type=type(error).__name__,message=str(error)),traceback=traceback.format_exc())
    save()
    raise
save()
print({key:value for key,value in report.items() if key in ('status','seconds','horizontal_alignment_relative_error','legacy_root_residual','corrected_root_residual','mode_checks','old_root_is_corrected_root','new_ocean_operator_calls')})
