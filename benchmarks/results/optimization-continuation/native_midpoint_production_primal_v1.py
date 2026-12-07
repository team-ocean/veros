"""Two-case native midpoint-production mechanism binding."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

os.environ['JAX_PLATFORMS']='cpu'
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from native_finite_energy_policy_v1 import simulation
from native_midpoint_production_policy_v1 import install

ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[2]
SP=ROOT/'native-midpoint-production-primal-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=ROOT/'native-midpoint-production-primal-v1-cpu'
OUT.mkdir(exist_ok=False);START=time.perf_counter()
report=dict(status='running',stage='admission',cases=[],native_steps=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.))


def ref(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:return {n:data[n] for n in data.files}


def save():
    report['seconds']=time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')


report.update(producer=ref(__file__),specification=ref(SP));save()
try:
    for item in SPEC['native_sources']:checked(item)
    checked(SPEC['policy']);checked(SPEC['simulation_helper']);checked(SPEC['primitive'])
    reference=json.loads(checked(SPEC['reference']).read_text())
    physical_proof=json.loads(checked(SPEC['reference_verification']).read_text());assert physical_proof['status']=='verified'
    column_proof=json.loads(checked(SPEC['column_verification']).read_text());assert column_proof['status']=='verified'
    column_pilot=json.loads(checked(SPEC['column_pilot']).read_text())
    column_data=read(column_pilot['pilot_trajectory'])
    nodes=[n for n in ast.parse(checked(SPEC['carry_helper']).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='snapshot']
    assert len(nodes)==1;exec(compile(ast.Module(body=nodes,type_ignores=[]),SPEC['carry_helper']['path'],'exec'),globals())
    policy=install();assert policy['helper']==SPEC['policy']
    report['policy']={n:v for n,v in policy.items() if not callable(v)}
    for label,amplitude in (('zero_shear',0.),('predicted_shear',SPEC['shear_amplitude'])):
        report['stage']=label;save()
        reference_case=next(r for r in reference['cases'] if r['label']==label)
        initial_reference=read(reference_case['initial'])
        model=simulation(dt_seconds=SPEC['dt_seconds'],energy_multiplier=SPEC['energy_multiplier'],shear_amplitude=amplitude,prandtl=1.)
        prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);carry=prepared.pack(model.state)
        settings=dict(model.state.settings.items());assert settings==reference_case['settings']
        provenance=collect(dict(setup='native_midpoint_production_primal_v1',device='cpu'),source_directory=OUT/(label+'-sources'))
        for name in ('runtime','versions','native_extensions','cpu_affinity'):assert provenance[name]==reference_case['provenance'][name]
        for name,digest in reference_case['provenance']['source_sha256'].items():assert ref(REPO/name)['sha256']==digest,name
        initial,schema=snapshot(OUT/(label+'-initial.npz'),carry);a=read(initial)
        assert a.keys()==initial_reference.keys() and len(a)==145
        for name in a:
            assert np.array_equal(a[name],initial_reference[name]),name
        endpoint,_=prepared.step(carry);jax.block_until_ready(endpoint);prepared.check_status(endpoint);report['native_steps']+=1
        assert report['native_steps']<=2
        final,final_schema=snapshot(OUT/(label+'-endpoint.npz'),endpoint);assert final_schema==schema
        b=read(final);assert all(np.isfinite(v).all() for v in b.values())
        expected=column_data['states'][6 if label=='zero_shear' else 0,1]
        errors={}
        for index,name in enumerate(('temp','salt','u','v','tke','Nsqr')):
            actual=b[name][2:4,2:4,:,int(b['tau'])]
            tolerance=1e-15 if name=='tke' else 1e-14 if name=='Nsqr' else 1e-11
            assert np.allclose(actual,expected[index],rtol=1e-11,atol=tolerance),('column endpoint',name)
            errors[name]=float(np.max(abs(actual-expected[index])))
        diagnostic=prepared.replace_variables(endpoint,tau=carry.variables.tau,taup1=endpoint.variables.tau)
        native_source=policy['physical_shear'](prepared._make_state(diagnostic.variables));native_source=np.asarray(native_source)
        path=OUT/(label+'-credited-source.npz');assert not path.exists();np.savez_compressed(path,rate=native_source)
        report['snapshot_bytes']+=path.stat().st_size;assert report['snapshot_bytes']<=SPEC['budget']['maximum_snapshot_bytes']
        report['cases'].append(dict(label=label,shear_amplitude=amplitude,settings=settings,provenance=provenance,initial=initial,endpoint=final,credited_source=ref(path),carry_schema=schema,column_endpoint_maximum_absolute_errors=errors))
        save()
    report.update(status='measured',stage='complete',decision='Two native midpoint cases match verified column endpoints. Independent full-carry CN momentum/tracer, midpoint source/root and KE-PE-TKE-heat checks are required before any native full hour, AD or adoption.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','native_steps','seconds','error')}),flush=True)
