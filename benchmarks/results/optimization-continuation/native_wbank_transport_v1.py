"""Native mixed-empty bank transport mechanism with full-carry captures."""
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
from native_finite_energy_policy_v1 import simulation
from native_midpoint_transport_policy_v4 import install

B=Path(__file__).resolve().parent
REPO=B.parents[2]
SP=B/'native-wbank-transport-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-wbank-transport-v1-cpu'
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
    with np.load(checked(item),allow_pickle=False) as data:return {n:data[n] for n in data.files}


def functions(item,names,scope):
    path=checked(item)
    nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)


def save():
    report['seconds']=time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')


report.update(producer=ref(__file__),specification=ref(SP))
save()
try:
    column_proof=json.loads(checked(SPEC['column_verification']).read_text())
    assert column_proof['status']=='verified' and column_proof['native_binding_admitted']
    column=json.loads(checked(column_proof['parent']).read_text());data=read(column['arrays'])
    reference=json.loads(checked(SPEC['native_reference']).read_text());original=read(reference['initial'])
    for item in SPEC['native_sources']:checked(item)
    for name in ('policy','primitive','simulation_helper'):checked(SPEC[name])
    functions(SPEC['carry_helper'],{'snapshot'},globals())
    report['policy']={k:v for k,v in install().items() if not callable(v)}
    assert report['policy']['helper']==SPEC['policy'] and report['policy']['primitive']==SPEC['primitive']
    for label in SPEC['cases']:
        case=next(c for c in column['cases'] if c['label']==label)
        report['stage']=label
        model=simulation(dt_seconds=SPEC['dt_seconds'],energy_multiplier=SPEC['energy_multiplier'],shear_amplitude=SPEC['shear_amplitude'],prandtl=1.)
        with model.state.settings.unlock():model.state.settings.alpha_tke=case['alpha_tke']
        prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
        carry=prepared.pack(model.state)
        for n,v in carry.variables.items():assert np.array_equal(np.asarray(v),original[n]),n
        before=data[label+'-before'];after=data[label+'-after'];aux=data[label+'-aux']
        ratio=before[4]/data['original'][4]
        carry=prepared.replace_variables(carry,tke=carry.variables.tke*jnp.asarray(ratio)[None,None,:,None])
        directory=OUT/label;directory.mkdir()
        initial,schema=snapshot(directory/'initial.npz',carry)
        settings=dict(model.state.settings.items())
        for n,v in settings.items():
            if n!='alpha_tke':assert v==reference['settings'][n],n
        provenance=collect(dict(setup='native_wbank_transport_v1',device='cpu'),source_directory=directory/'sources')
        for n in ('runtime','versions','native_extensions','cpu_affinity'):assert provenance[n]==reference['provenance'][n],n
        for n,digest in reference['provenance']['source_sha256'].items():assert ref(REPO/n)['sha256']==digest,n
        parameters,inputs=prepared.validate_parameters(None),prepared.validate_step_inputs(None)
        executable=prepared._compiled_step.lower(carry,parameters,inputs).compile()
        endpoint,_=executable(carry,parameters,inputs);jax.block_until_ready(endpoint);prepared.check_status(endpoint)
        report['native_steps']+=1;assert report['native_steps']<=3
        endpoint_item,actual_schema=snapshot(directory/'endpoint.npz',endpoint)
        assert schema==actual_schema
        b=read(endpoint_item);t=int(b['tau']);errors={}
        assert len(b)==145 and all(np.isfinite(v).all() for v in b.values())
        for i,n in enumerate(('temp','salt','u','v','tke','Nsqr')):
            actual=b[n][2:4,2:4,:,t]
            atol=1e-15 if n=='tke' else 1e-14 if n=='Nsqr' else 1e-11
            assert np.allclose(actual,after[i],rtol=1e-11,atol=atol),n
            errors[n]=float(np.max(abs(actual-after[i])))
        assert np.allclose(b['kappaM'][2:4,2:4],aux[0],rtol=1e-11,atol=1e-15)
        assert np.allclose(b['tke_diss'][2:4,2:4],aux[2]*aux[3],rtol=1e-11,atol=1e-18)
        report['cases'].append(dict(label=label,settings=settings,provenance=provenance,initial=initial,endpoint=endpoint_item,carry_schema=schema,column_errors=errors))
        save()
    assert report['native_steps']==3
    report.update(status='measured',stage='complete',decision='Three native full-carry transported-bank mechanisms match the independently verified column. Saved-state native source/dense-CN/transport/moment/budget reconstruction remains required before native-hour accuracy work.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
    save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_steps','seconds','error')}),flush=True)
