"""Full native V6 one-step products with physical and background work controls."""
import ast
import copy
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
from native_midpoint_background_policy_v9 import install
from veros.core.numerics import calc_initial_conditions_kernel
from veros.routines import tracing_context
from veros.checkpointing import CheckpointedIntegrator,BinomialSchedule

B=Path(__file__).resolve().parent
SP=B/'native-background-depletion-tail-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-depletion-tail-v1-cpu'
OUT.mkdir(exist_ok=False);START=time.perf_counter()
report=dict(status='running',stage='admission',evaluations=[],products=[],checks=[],native_evaluations=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.))


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def save():
    report['seconds']=time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')


def check(value,name,detail=None):
    report['checks'].append(dict(name=name,passed=bool(value),detail=detail));save();assert bool(value),name


def arrays(label,**values):
    path=OUT/(label+'.npz');assert not path.exists()
    np.savez_compressed(path,**{n:np.asarray(v) for n,v in values.items()})
    assert sum(p.stat().st_size for p in OUT.glob('*.npz'))<=SPEC['budget']['maximum_saved_bytes']
    return ref(path)


def request(label,ad=False):
    report['stage']=label;report['native_evaluations']+=1;report['AD_calls']+=int(ad)
    assert report['native_evaluations']<=SPEC['budget']['native_evaluations'] and report['AD_calls']<=SPEC['budget']['AD_calls'];save()


def capture(label,carry):
    item,schema=snapshot(OUT/(label+'.npz'),carry);assert schema==report['carry_schema'];return item


report.update(producer=ref(__file__),specification=ref(SP),cases=[]);save()
try:
    checked(SPEC['producer'])
    probe=json.loads(checked(SPEC['precision_probe']).read_text());check(probe['status']=='measured' and probe['mechanism_probe_passed'],'relative precision mechanism admitted')
    for n in ('policy','primitive','simulation_helper','carry_helper'):checked(SPEC[n])
    for item in SPEC['native_sources']:checked(item)
    mixed=json.loads(checked(SPEC['mixed_suboperator_verification']).read_text());check(mixed['status']=='verified' and mixed['mixed_zero_right_products_admitted'],'verified unique-active suboperator products')
    proof=json.loads(checked(SPEC['primal_verification']).read_text());prior=json.loads(checked(proof['parent']).read_text());canonical=next(c for c in prior['cases'] if c['label']=='limited-heating')
    helper=checked(SPEC['carry_helper']);nodes=[n for n in ast.parse(helper.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'snapshot','restore'}];assert len(nodes)==2;exec(compile(ast.Module(body=nodes,type_ignores=[]),str(helper),'exec'),globals())
    report['policy']={n:v for n,v in install().items() if not callable(v)}
    model=simulation(dt_seconds=SPEC['dt_seconds']);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True)
    initial=restore(canonical['initial'],prepared.pack(model.state),canonical['carry_schema'])
    report.update(settings=dict(model.state.settings.items()),carry_schema=canonical['carry_schema'],provenance=collect(dict(setup='native_background_depletion_tail_v1',device='cpu'),source_directory=OUT/'sources'))
    check(report['settings']==prior['settings'],'same native settings')
    for n in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][n]==prior['provenance'][n],'compatible runtime '+n)
    source=json.loads(checked(SPEC['two_step_report']).read_text());check(json.loads(checked(SPEC['two_step_verification']).read_text())['two_step_funding_products_admitted'],'two-step prerequisites admitted');row=source['cases'][0]
    current=restore(row['endpoint'],prepared.pack(model.state),source['carry_schema']);report['initial']=capture('tail-input',current)
    expected,actual=read(row['endpoint']),read(report['initial']);check(expected.keys()==actual.keys() and all(np.array_equal(expected[n],actual[n]) for n in expected),'exact retained two-step endpoint')
    report['trajectory']=[];active=SPEC['expected_active_interface'];stop='step cap';crossed=False
    for index in range(SPEC['budget']['native_evaluations']):
        request('tail-step-'+str(index+3));before=current;initial_item=report['initial'] if index==0 else report['trajectory'][-1]['endpoint'];current,_=prepared.step(before);prepared.check_status(current);endpoint_item=capture('tail-step-'+str(index+3),current)
        oldbank=np.asarray(before.variables.research_background_energy[2:4,2:4,:3]);newbank=np.asarray(current.variables.research_background_energy[2:4,2:4,:3]);ratio=np.divide(newbank[...,active],oldbank[...,active],out=np.zeros_like(newbank[...,active]),where=oldbank[...,active]>0)
        entry=dict(step=index+3,initial=initial_item,endpoint=endpoint_item,time=float(current.variables.time),incoming_active_bank=float(oldbank[0,0,active]),remaining_active_bank=float(newbank[0,0,active]),maximum_remaining_fraction=float(np.max(ratio)),selected_factor=float(current.variables.research_background_factor[2,2]),strict_nonnegative=bool(np.all(newbank>=0)),relative_precision_pass=bool(np.all(ratio<=500*np.finfo(float).eps)),all_finite=bool(np.isfinite(np.asarray(current.variables.temp)).all() and np.isfinite(newbank).all()))
        report['trajectory'].append(entry);save()
        if not entry['all_finite'] or not entry['strict_nonnegative'] or not entry['relative_precision_pass']:
            stop='first failed finite/nonnegative/500epsilon exhaustion criterion';break
        if crossed:stop='one native step beyond first exact zero';break
        crossed=bool(np.all(newbank[...,active]==0))
    report.update(status='measured',stage='complete',exact_zero_reached=crossed,stop_reason=stop,decision='Saved native trajectory to first depletion precision failure or one step beyond exact zero. Independent physical audit required; no longer-window sensitivity admission.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_evaluations','AD_calls','seconds','stop_reason','error')}))
if report['status']!='measured':raise SystemExit(1)
