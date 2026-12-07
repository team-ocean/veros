"""One-step preflight for appreciable stratification feedback."""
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
from native_finite_energy_coupled_policy_v3 import install

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[2]
SP=ROOT/'native-finite-energy-coupled-feedback-preflight-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=ROOT/'native-finite-energy-coupled-feedback-preflight-v1-cpu'
OUT.mkdir(exist_ok=False)
START=time.perf_counter()
LD=np.longdouble
report=dict(status='running',stage='admission',producer=None,specification=None,levels=[],new_native_steps=0,
            reused_native_steps=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.),physical_checks=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:
        return {n:data[n] for n in data.files}


def save():
    report['seconds']=time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2,default=lambda value: value.item() if isinstance(value,np.generic) else str(value))+'\n')


def functions(item,names,scope):
    source=checked(item)
    nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),scope)


def check(value,name):
    report['physical_checks']+=1
    assert bool(value),name


report.update(producer=ref(__file__),specification=ref(SP))
save()
try:
    reference=json.loads(checked(SPEC['reference']).read_text())
    assert reference['status']=='verified' and reference['temporal_gates']['passed']
    for item in SPEC['native_sources']:checked(item)
    checked(SPEC['policy']);checked(SPEC['simulation_helper'])
    functions(SPEC['carry_helper'],{'snapshot'},globals())
    report['policy']=install()
    assert report['policy']['helper']==SPEC['policy']
    model=simulation(dt_seconds=SPEC['dt_seconds'],energy_multiplier=SPEC['energy_multiplier'],prandtl=1.)
    prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
    carry=prepared.pack(model.state)
    settings=dict(model.state.settings.items())
    weak=json.loads(checked(SPEC['weak_producer_report']).read_text())['levels'][0]
    for name,value in settings.items():
        if name not in ('dt_mom','dt_tracer','runlen'):assert value==weak['settings'][name],name
    provenance=collect(dict(setup='native_coupled_feedback_preflight_v1',device='cpu'),source_directory=OUT/'sources')
    for name in ('runtime','versions','native_extensions','cpu_affinity'):assert provenance[name]==weak['provenance'][name],name
    report.update(settings=settings,provenance=provenance)
    initial,schema=snapshot(OUT/'initial.npz',carry)
    old=read(weak['initial']);actual=read(initial)
    assert actual.keys()==old.keys() and len(actual)==145
    for name,value in actual.items():
        expected=old[name]*SPEC['energy_multiplier'] if name=='tke' else old[name]
        assert np.array_equal(value,expected),name
    report.update(initial=initial,carry_schema=schema,stage='first_step')
    final,_=prepared.step(carry);jax.block_until_ready(final);prepared.check_status(final)
    report['new_native_steps']=1
    endpoint,end_schema=snapshot(OUT/'endpoint.npz',final)
    assert end_schema==schema
    final_arrays=read(endpoint)
    assert all(np.isfinite(v).all() for v in final_arrays.values())
    report.update(status='measured',stage='complete',endpoint=endpoint,
                  decision='Await independent saved verification of root, budgets, actual feedback and clipping margins before any full-hour run.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
    save()
print(json.dumps({k:report.get(k) for k in ('status','new_native_steps','seconds','error')}),flush=True)
