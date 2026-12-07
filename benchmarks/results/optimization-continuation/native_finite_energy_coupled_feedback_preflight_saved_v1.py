"""Independently verify the amplified-energy first-step feedback experiment."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

ROOT=Path(__file__).resolve().parent
SP=ROOT/'native-finite-energy-coupled-feedback-preflight-v1-specification.json'
OUT=ROOT/'native-finite-energy-coupled-feedback-preflight-saved-v1.json'
assert not OUT.exists()
START=time.perf_counter();LD=np.longdouble
report=dict(status='running',checks=[],new_model_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as values:
        return {n:values[n] for n in values.files}


def check(value,name):
    report['checks'].append(dict(name=name,passed=bool(value)))
    assert bool(value),name


def functions(item,names,scope):
    source=checked(item)
    nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen oracle functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),scope)


try:
    spec=json.loads(SP.read_text())
    parent_path=ROOT/'native-finite-energy-coupled-feedback-preflight-v1-cpu/result.json'
    parent=json.loads(parent_path.read_text())
    check(parent['status']=='measured' and parent['new_native_steps']==1 and parent['AD_calls']==0,'one completed ordinary step')
    checked(parent['producer']);check(parent['producer']==spec['producer'] and parent['specification']==ref(SP),'frozen producer/spec')
    for item in spec['native_sources']:checked(item)
    for name in ('policy','simulation_helper','physical_helper'):checked(spec[name])
    guard_path=ROOT/'native-finite-energy-coupled-feedback-preflight-v1-cpu-guard.json'
    guard=json.loads(guard_path.read_text())
    check('status' not in guard and 'stop_reason' not in guard,'clean terminal guard')
    weak=json.loads(checked(spec['weak_producer_report']).read_text())['levels'][0]
    check(all(parent['provenance'][key]==weak['provenance'][key] for key in ('versions','runtime','native_extensions','cpu_affinity')),'same runtime')
    a,b,old=read(parent['initial']),read(parent['endpoint']),read(weak['initial'])
    check(a.keys()==b.keys()==old.keys() and len(a)==145,'all full-carry fields')
    check(all(np.array_equal(a[n],old[n]*spec['energy_multiplier'] if n=='tke' else old[n]) for n in a),'only positive initial energy changed')
    check(all(np.isfinite(v).all() for v in b.values()),'all finite endpoint fields')
    check(float(b['time'])==spec['dt_seconds'] and int(b['itt'])==1 and int(b['carry_failure_code'])==0 and int(b['carry_failed_iteration'])==-1,'exact clocks/status')
    check(all(np.array_equal(a[n],b[n]) for n in ('dzt','dzw','zt','zw','maskT','maskU','maskV','maskW','area_t','kbot')),'unchanged physical geometry')
    solver_proof=json.loads(checked(spec['solver_verification']).read_text())
    solver=dict(np=np,LD=LD)
    functions(solver_proof['producer'],{'matrix','solve'},solver)
    oracle=dict(np=np,LD=LD,check=check)
    functions(spec['physical_helper'],{'audit'},oracle)
    physical=oracle['audit'](a,b,parent['settings'],LD(spec['PE_recovery_bound_J']),solver)
    t0,t1=int(a['tau']),int(b['tau'])
    n0=a['Nsqr'][2:4,2:4,:-1,t0].astype(LD);n1=b['Nsqr'][2:4,2:4,:-1,t1].astype(LD)
    raw_length=np.sqrt(2*a['tke'][2:4,2:4,:-1,t0].astype(LD))/np.sqrt(np.maximum(LD('1e-12'),n0))
    upper=np.minimum(-a['zw'][:-1].astype(LD)+a['dzw'][:-1].astype(LD)/2,a['ht'][2:4,2:4,None].astype(LD)+a['zw'][:-1].astype(LD))
    check(np.all(raw_length<upper),'no new internal mixing-length cap')
    relative=float(np.max(abs((n1-n0)/n0)))
    check(relative>0 and np.all(n1>0),'resolved stable stratification feedback')
    report.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=ref(parent_path),guard=ref(guard_path),
                  physical=physical,maximum_relative_buoyancy_change=relative,
                  initial_internal_length_maximum_cap_fraction=float(np.max(raw_length/upper)),
                  minimum_initial_internal_length_margin_m=float(np.min(upper-raw_length)),
                  full_hour_accuracy_established=False,
                  decision='One-step physical/root/feedback preflight passes. Admit only a separately specified full-hour comparison under unchanged original allocation gates; no full-hour accuracy, derivative or adoption claim.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report.get(k) for k in ('status','maximum_relative_buoyancy_change','seconds','error')}),flush=True)
