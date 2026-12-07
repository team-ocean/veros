"""Short native pilot of finite background work and surface boundary input."""
import ast
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
os.environ['JAX_PLATFORMS']='cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from native_background_simulation_v1 import simulation
from native_midpoint_background_policy_v5 import install

B=Path(__file__).resolve().parent
SP=B/'native-background-bank-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-background-bank-v1-cpu'
OUT.mkdir(exist_ok=False)
START=time.perf_counter()
report=dict(status='running',stage='admission',cases=[],native_steps=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.))


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def save():
    report['seconds']=time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')


report.update(producer=ref(__file__),specification=ref(SP))
save()
try:
    checked(SPEC['producer'])
    for name in ('policy','simulation_helper','primitive','carry_helper'):checked(SPEC[name])
    for item in SPEC['native_sources']:checked(item)
    parent=json.loads(checked(SPEC['V4_reference']).read_text())
    control=next(c for c in parent['cases'] if c['label']=='empty-coupled')
    reference=read(control['initial'])
    source=checked(SPEC['carry_helper'])
    nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='snapshot']
    assert len(nodes)==1
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
    report['policy']={n:v for n,v in install().items() if not callable(v)}
    assert report['policy']['helper']==SPEC['policy'] and report['policy']['primitive']==SPEC['primitive']
    model=simulation(dt_seconds=SPEC['dt_seconds'])
    report['settings']=dict(model.state.settings.items())
    for n,v in report['settings'].items():
        if n!='identifier':assert v==control['settings'][n],n
    report['provenance']=collect(dict(setup='native_background_bank_v1',device='cpu'),source_directory=OUT/'sources')
    for n in ('runtime','versions','native_extensions','cpu_affinity'):assert report['provenance'][n]==control['provenance'][n],n
    prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
    template=prepared.pack(model.state)
    parameters,inputs=prepared.validate_parameters(None),prepared.validate_step_inputs(None)
    executable=prepared._compiled_step.lower(template,parameters,inputs).compile()
    for trial in SPEC['trials']:
        report['stage']=trial['label'];directory=OUT/trial['label'];directory.mkdir()
        updates={}
        if trial['label']=='V4-control':
            updates={n:jnp.asarray(reference[n]) for n in template.variables.fields() if n in reference}
        updates['research_background_energy']=trial['background_specific_energy']*template.variables.maskW*jnp.asarray([1.,1.,1.,0.])[None,None,:]
        updates['forc_temp_surface']=trial['surface_temperature_flux']*template.variables.maskT[...,-1]
        carry=prepared.replace_variables(template,**updates)
        initial,schema=snapshot(directory/'initial.npz',carry)
        endpoint,_=executable(carry,parameters,inputs);jax.block_until_ready(endpoint);prepared.check_status(endpoint)
        report['native_steps']+=1;assert report['native_steps']<=SPEC['budget']['native_steps']
        final,end_schema=snapshot(directory/'endpoint.npz',endpoint);assert schema==end_schema
        b=read(final);assert all(np.isfinite(v).all() for v in b.values())
        report['cases'].append(dict(**trial,initial=initial,endpoint=final,carry_schema=schema,
            minimum_physical_TKE=float(b['tke'][2:4,2:4,:,int(b['tau'])].min()),
            minimum_background_energy=float(b['research_background_energy'][2:4,2:4].min()),
            selected_background_factor=b['research_background_factor'][2:4,2:4].tolist()))
        save()
    assert report['native_steps']==7
    report.update(status='measured',stage='complete',decision='Seven native full-step pilot cases measured. Independent centered tracer equations, finite PE and boundary input, both reservoirs, active limiter and V4control reconstruction are required before admission.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_steps','seconds','error')}))
