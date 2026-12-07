"""Reconstruct all midpoint-hour states and unchanged numerical gates."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.linalg import expm

B=Path(__file__).resolve().parent
SP=B/'centered-production-hour-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'centered-production-hour-saved-v1.json'
assert not OUT.exists()
START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,pairs_checked=0,levels=[],new_native_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def check(condition,name):
    result['checks']+=1
    assert bool(condition),name


def functions(item,names,scope):
    path=checked(item)
    nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen oracle functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)


try:
    checked(SPEC['producer'])
    parent=json.loads(checked(SPEC['parent']).read_text());checked(parent['producer'])
    primary=json.loads(checked(parent['specification']).read_text())
    check(parent['status']=='measured' and parent['new_column_steps']==1792 and parent['reused_column_steps']==1,'complete admitted column hour')
    check([level['steps'] for level in parent['levels']]==primary['levels']+[1],'unchanged original resolutions')
    pilot_verified=json.loads(checked(primary['pilot_verification']).read_text())
    check(pilot_verified['status']=='verified','independent pilot admission')
    pilot=json.loads(checked(primary['pilot']).read_text())
    pilot_spec=json.loads(checked(pilot['specification']).read_text())
    previous=json.loads(checked(pilot_spec['parent']).read_text())
    previous_spec=json.loads(checked(previous['specification']).read_text())
    native=json.loads(checked(previous_spec['native_parent']).read_text())
    settings=native['levels'][0]['settings']
    with np.load(checked(native['levels'][0]['initial']),allow_pickle=False) as data:
        original={n:data[n] for n in data.files}
    constants={};eos=checked(SPEC['eos'])
    for node in ast.parse(eos.read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),str(eos),'eval'),{},constants)
    solver=dict(np=np,LD=LD);functions(SPEC['solver'],{'matrix','solve'},solver)
    oracle=dict(np=np,LD=LD,check=check,expm=expm)
    functions(pilot_verified['producer'],{'audit'},oracle)
    gates=dict(np=np,LD=LD);functions(SPEC['gate_helper'],{'gates'},gates)
    allocations=[]
    for level in parent['levels']:
        with np.load(checked(level['trajectory']),allow_pickle=False) as data:
            states=data['states'];auxiliary=data['auxiliary'];residuals=data['residuals']
            geometry=tuple(data[n] for n in ('h','d','z','limit','area_sum'))
        count,dt=level['steps'],level['dt_seconds']
        check(states.shape==(count+1,6,4) and auxiliary.shape==(count,5,4) and residuals.shape==(count,),'complete saved arrays')
        tau=int(original['tau'])
        check(np.array_equal(states[0],np.stack([original[n][2,2,:,tau] for n in ('temp','salt','u','v','tke','Nsqr')])),'same original physical initial state')
        check(all(np.array_equal(geometry[i],original[n]) for i,n in enumerate(('dzt','dzw','zt')))
              and geometry[-1]==np.sum(original['area_t'][2:4,2:4]),'same original geometry')
        if count==256:
            with np.load(checked(pilot['pilot_trajectory']),allow_pickle=False) as data:
                check(np.array_equal(states[:2],data['states'][0]) and np.array_equal(auxiliary[0],data['auxiliary'][0]),'exact verified prefix reuse')
        metrics=[]
        for index in range(count):
            physical=oracle['audit'](states[index],states[index+1],auxiliary[index],dt,geometry,settings,constants,solver,primary['unchanged_criteria']['PE_work_absolute_recovery_J'])
            check(residuals[index]<=primary['unchanged_criteria']['root_residual'],'saved root bound')
            metrics.append(physical);result['pairs_checked']+=1
        names=('PE_gain_J','TKE_heat_J','BE_heat_J','physical_shear_J','KE_change_J','actual_mixing_work_J','independent_recovery_bound_J')
        allocation={n:float(sum(LD(row[n]) for row in metrics)) for n in names}
        allocation.update(initial_bank_J=metrics[0]['initial_bank_J'],remaining_TKE_J=metrics[-1]['remaining_TKE_J'])
        h,d,z,limit,area=(np.asarray(x,dtype=LD) for x in geometry)
        pe=LD(settings['grav'])*LD(settings['rho_0'])*np.sum((-LD(constants['betaT'])*(states[-1,0].astype(LD)-states[0,0].astype(LD))+LD(constants['betaS'])*(states[-1,1].astype(LD)-states[0,1].astype(LD)))*area*h*z)
        check(abs(pe-allocation['PE_gain_J'])<=count*primary['unchanged_criteria']['PE_work_absolute_recovery_J'],'endpoint PE telescoping')
        allocation['PE_gain_J']=float(pe)
        bound=allocation['independent_recovery_bound_J'];bank=allocation['initial_bank_J']
        check(abs(allocation['PE_gain_J']-allocation['actual_mixing_work_J'])<=count*primary['unchanged_criteria']['PE_work_absolute_recovery_J']
              and abs(bank+allocation['physical_shear_J']-allocation['actual_mixing_work_J']-allocation['TKE_heat_J']-allocation['remaining_TKE_J'])<=bound
              and abs(allocation['KE_change_J']+pe+allocation['remaining_TKE_J']-bank+allocation['TKE_heat_J'])<=bound,'complete full-hour physical recovery')
        allocations.append(allocation)
        result['levels'].append(dict(steps=count,allocation=allocation,trajectory=level['trajectory'],
            maximum_internal_cap_fraction=max(r['maximum_internal_cap_fraction'] for r in metrics),
            maximum_root_residual=max(r['root_residual'] for r in metrics),
            maximum_bank_relative_error=max(r['bank_relative_error'] for r in metrics),
            maximum_PE_work_error_J=max(r['PE_work_error_J'] for r in metrics),
            maximum_relative_buoyancy_change=float(np.max(abs(states[:,5,:-1]/states[0,5,:-1]-1)))))
    decision=gates['gates'](allocations[:3],allocations[-1])
    decision['scope']='Separate midpoint homogeneous column only. CN kinetic energy identity has zero backward-Euler heat; original BE policy and failures unchanged. Native carry and derivatives unverified.'
    source_results=[]
    for name in ('physical_shear_J','KE_change_J'):
        d0,d1=(abs(LD(allocations[i+1][name])-LD(allocations[i][name])) for i in (0,1))
        f0=sum(LD(r['independent_recovery_bound_J']) for r in allocations[:2]);f1=sum(LD(r['independent_recovery_bound_J']) for r in allocations[1:3])
        resolved=bool(d0>f0 and d1>f1);order=float(np.log2(d0/d1)) if resolved else None
        passed=bool(d1<=LD('.01')*bank and (not resolved or order>=.8))
        source_results.append(dict(quantity=name,fine_difference_initial_bank_fraction=float(d1/bank),observed_order=order,passed=passed))
    guard=json.loads(checked(SPEC['parent_guard']).read_text())
    check('status' not in guard and 'stop_reason' not in guard,'clean full-hour guard')
    check(result['pairs_checked']==1793,'all original-level and hourly pairs reconstructed')
    source_passed=all(r['passed'] for r in source_results)
    result.update(status='verified',temporal_gates=decision,source_transfer_gates=dict(passed=source_passed,comparisons=source_results),
                  producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
                  decision='Independent midpoint column physics verified. '+('Original hour allocation/source gates pass; admit only smallest native mechanism binding.' if decision['passed'] and source_passed else 'Original allocation/source gates fail; native binding remains deferred.'))
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2,default=lambda value:value.item())+'\n')
print(json.dumps({n:result.get(n) for n in ('status','checks','pairs_checked','seconds','error')}),flush=True)
