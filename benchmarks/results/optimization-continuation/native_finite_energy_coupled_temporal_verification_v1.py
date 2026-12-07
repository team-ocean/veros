"""Verify full-hour coupled-energy trajectories from immutable saved carries."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

ROOT=Path(__file__).resolve().parent
SP=ROOT/'native-finite-energy-coupled-temporal-verification-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=ROOT/'native-finite-energy-coupled-temporal-verification-v1.json'
assert not OUT.exists()
START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,levels=[],physical_pairs_checked=0,new_model_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as values:
        return {name:values[name] for name in values.files}


def check(condition,name):
    result['checks']+=1
    assert bool(condition),name


def functions(item,names,scope):
    p=checked(item)
    nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen oracle functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),scope)


def run():
    parent=json.loads(checked(SPEC['parent']).read_text())
    primary=json.loads(checked(parent['specification']).read_text())
    checked(parent['producer'])
    for item in primary['native_sources']:checked(item)
    for name in ('policy','simulation_helper','carry_helper','physical_helper','gate_helper'):checked(primary[name])
    check(parent['status']=='running' and parent['stage']=='integration-1024' and parent['new_native_steps']==1761
          and parent['reused_native_steps']==32 and parent['AD_calls']==0,'complete frozen campaign')
    guard=json.loads(checked(SPEC['parent_guard']).read_text())
    check(guard['status']=='error' and guard['returncode']==1 and guard['stop_reason'] is None
          and guard['resource_budget']['seconds']<=primary['budget']['timeout_seconds'],'terminal report-writer failure within resource cap')
    log=checked(SPEC['failed_log']).read_text()
    check('not JSON serializable' in log and 'independent_recovery_passed' in log and 'temporal_gates' in log,'recorded NumPy Boolean serialization failure')
    pilot_verification=json.loads(checked(primary['pilot_verification']).read_text())
    pilot=json.loads(checked(primary['pilot']).read_text())
    check(pilot_verification['status']=='verified','verified reused prefix')
    solver_verification=json.loads(checked(primary['solver_verification']).read_text())
    solver=dict(np=np,LD=LD)
    functions(solver_verification['producer'],{'matrix','solve'},solver)
    oracle=dict(np=np,LD=LD,check=check)
    functions(primary['physical_helper'],{'audit'},oracle)
    gates=dict(np=np,LD=LD)
    functions(primary['gate_helper'],{'gates'},gates)
    original=read(primary['original_initial']);pilot_initial=read(pilot['initial'])
    allocations=[]
    for count,level in zip(primary['levels'],parent['levels'],strict=True):
        settings=level['settings'];dt=3600/count
        check(settings['dt_tracer']==settings['dt_mom']==level['dt_seconds']==dt,'original timesteps')
        for name,value in settings.items():
            if name not in ('dt_mom','dt_tracer','runlen'):check(value==pilot_verification['settings'][name],'unchanged physics '+name)
        initial=read(level['initial'])
        check(initial.keys()==pilot_initial.keys() and len(initial)==145,'complete full-carry schema')
        check(all(np.array_equal(initial[n],pilot_initial[n]) for n in initial),'same full initial carry')
        check(all(np.array_equal(initial[n],original[n]) for n in original),'original98variable initial state')
        if count==256:
            fresh=read(level['runtime_preflight']['endpoint']);saved=read(pilot['steps'][0]['endpoint'])
            check(fresh.keys()==saved.keys() and all(np.array_equal(fresh[n],saved[n]) for n in fresh),'current-runtime firststep full replay')
        rows=[json.loads(line) for line in checked(level['journal']).read_text().splitlines()]
        check(len(rows)==count,'every saved time step')
        last=level['initial'];a=initial;metrics=[]
        for index,row in enumerate(rows):
            check(row['step']==index+1,'ordered journal')
            if count==256 and index==0:
                check(row['input']==pilot['initial'],'reused initial endpoint identity')
                check(all(np.array_equal(a[n],read(row['input'])[n]) for n in a),'reused initial full carry')
            else:check(row['input']==last,'exact adjacent state chain')
            b=read(row['endpoint'])
            check(a.keys()==b.keys() and all(a[n].shape==b[n].shape and a[n].dtype==b[n].dtype and np.isfinite(b[n]).all() for n in a),'finite full carry')
            check(float(b['time'])==(index+1)*dt and float(b['time']-a['time'])==dt and int(b['itt'])==index+1,'exact clocks')
            check(int(b['tau'])==int(a['taup1']) and int(b['taum1'])==int(a['tau']) and int(b['taup1'])==int(a['taum1']),'history slot rotation')
            check(int(b['carry_failure_code'])==0 and int(b['carry_failed_iteration'])==-1,'valid carry flags')
            check(all(np.array_equal(b[n],initial[n]) for n in ('dzt','dzw','zt','zw','area_t','maskT','maskU','maskV','maskW','kbot')),'fixed physical geometry')
            check(all(np.array_equal(b[n],initial[n]) for n in initial if n.startswith('diagnostic_')),'disabled diagnostic state preserved')
            physical=oracle['audit'](a,b,settings,LD(primary['PE_recovery_bound_J']),solver)
            for name,value in row['physical'].items():
                check(np.isclose(physical[name],value,rtol=1e-6,atol=1e-7),'independent monitor reconstruction '+name)
            metrics.append(physical);result['physical_pairs_checked']+=1
            last=row['endpoint'];a=b
        check(last==level['final'] and float(a['time'])==3600.,'same final physical hour')
        bank=metrics[0]['initial_bank_J']
        work=sum(LD(r['work_J']) for r in metrics);heat=sum(LD(r['heat_J']) for r in metrics)
        # Endpoint PE independently checks the telescoped step ledger.
        t0,t1=int(initial['tau']),int(a['tau'])
        delta=-LD('0.000167')*(a['temp'][2:4,2:4,:,t1].astype(LD)-initial['temp'][2:4,2:4,:,t0].astype(LD))
        delta+=LD('0.00078')*(a['salt'][2:4,2:4,:,t1].astype(LD)-initial['salt'][2:4,2:4,:,t0].astype(LD))
        pe=LD(settings['grav'])*LD(1024)*np.sum(delta*initial['dzt'].astype(LD)*initial['zt'].astype(LD)*initial['area_t'][2:4,2:4,None].astype(LD),dtype=LD)
        remaining=metrics[-1]['remaining_bank_J'];bound=LD(primary['PE_recovery_bound_J'])*count
        check(abs(pe-sum(LD(r['PE_gain_J']) for r in metrics))<=LD('1e-8')*bound,'endpoint versus step potential energy')
        check(abs(pe-work)<=bound and abs(bank-work-heat-remaining)<=LD('1e-12')*bank,'full-hour physical budget')
        allocation=dict(initial_bank_J=bank,actual_mixing_work_J=float(work),PE_gain_J=float(pe),TKE_heat_J=float(heat),remaining_TKE_J=remaining,BE_heat_J=0.,independent_recovery_bound_J=float(bound))
        for name,value in allocation.items():check(np.isclose(value,level['allocation'][name],rtol=1e-10,atol=1e-5),'allocation reconstruction '+name)
        allocations.append(allocation)
        result['levels'].append(dict(steps=count,allocation=allocation,
            maximum_root_residual=max(r['root_maximum_error'] for r in metrics),maximum_bank_relative_error=max(r['bank_relative_error'] for r in metrics),
            maximum_PE_work_error_J=max(r['PE_work_error_J'] for r in metrics),journal=level['journal'],initial=level['initial'],final=level['final']))
    hourly=json.loads(checked(primary['coupled_hourly']).read_text())['physical']
    hourly_allocation=dict(PE_gain_J=hourly['potential_energy_change_J'],TKE_heat_J=hourly['totals']['heat_J'],BE_heat_J=0.,remaining_TKE_J=hourly['totals']['remaining_bank_J'])
    decision=gates['gates'](allocations,hourly_allocation)
    check(result['physical_pairs_checked']==1792,'all original levels independently reconstructed')
    reference=json.loads(checked(primary['temporal_reference']).read_text())
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],temporal_gates=decision,
                  original_hourly_failure_preserved=reference['temporal_gates']['hourly_comparison'],
                  failed_guard=SPEC['parent_guard'],failed_log=SPEC['failed_log'],serialization_failure_preserved=True,
                  scope='Independent saved reconstruction of the unsheared homogeneous linear-EOS one-hour coupled policy. Numerical temporal allocation only; no shear, transported banks, nonlinear EOS, active boundary, full-trajectory AD, global uniqueness or production adoption.',
                  decision='Read independently reconstructed unchanged common-hour gates. A passing scoped numerical temporal test cannot erase the original hourly failure or establish broader physical adequacy.')


try:
    run()
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START
def json_scalar(value):
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)

OUT.write_text(json.dumps(result,indent=2,default=json_scalar)+'\n')
print(json.dumps({k:result.get(k) for k in ('status','physical_pairs_checked','seconds','error')}),flush=True)
