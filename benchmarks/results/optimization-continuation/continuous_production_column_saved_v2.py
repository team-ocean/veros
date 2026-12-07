"""Independent reconstruction of saved continuous-production columns."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.linalg import expm

B = Path(__file__).resolve().parent
SP = B/'continuous-production-column-saved-v2-specification.json'
SPEC = json.loads(SP.read_text())
OUT = B/'continuous-production-column-saved-v2.json'
assert not OUT.exists()
START = time.perf_counter()
LD = np.longdouble
result = dict(status='running', checks=0, pairs_checked=0, levels=[], new_native_steps=0, AD_calls=0)


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path']) == item, item['path']
    return Path(item['path'])


def check(condition, name):
    result['checks'] += 1
    assert bool(condition), name


def functions(item, names, scope):
    path = checked(item)
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    check(len(nodes) == len(names), 'independent frozen functions')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)


try:
    checked(SPEC['producer'])
    parent = json.loads(checked(SPEC['parent']).read_text())
    primary = json.loads(checked(parent['specification']).read_text())
    checked(parent['producer'])
    check(parent['status']=='measured' and parent['shadow_steps']==256 and parent['column_steps']==1794,
          'complete declared column experiment')
    guard = json.loads(checked(SPEC['parent_guard']).read_text())
    check('status' not in guard and 'stop_reason' not in guard, 'clean worker guard')
    native = json.loads(checked(primary['native_parent']).read_text())
    settings = native['levels'][0]['settings']
    with np.load(checked(native['levels'][0]['initial']), allow_pickle=False) as data:
        original = {n:data[n] for n in data.files}
    solver = dict(np=np, LD=LD)
    functions(SPEC['solver'], {'matrix', 'solve'}, solver)
    gate_scope = dict(np=np, LD=LD)
    functions(SPEC['gate_helper'], {'gates'}, gate_scope)
    constants = {}
    eos = checked(SPEC['eos'])
    for node in ast.parse(eos.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            constants[node.targets[0].id] = eval(compile(ast.Expression(node.value), str(eos), 'eval'), {}, constants)
    rho, g, bt, bs = (LD(settings['rho_0']), LD(settings['grav']), LD(constants['betaT']), LD(constants['betaS']))
    allocations = []
    for level in parent['levels']:
        with np.load(checked(level['trajectory']), allow_pickle=False) as data:
            a = {n:data[n].astype(LD) for n in data.files}
        count, dt = level['steps'], LD(level['dt_seconds'])
        states, auxiliary = a['states'], a['auxiliary']
        h, d, z, area = (a[n] for n in ('h','d','z','area_sum'))
        check(states.shape==(count+1,6,4) and auxiliary.shape==(count,5,4), 'complete column trajectory')
        tau = int(original['tau'])
        check(np.array_equal(states[0], np.stack([original[n][2,2,:,tau] for n in ('temp','salt','u','v','tke','Nsqr')])), 'original physical initial state')
        check(all(np.array_equal(a[key], original[name]) for key,name in (('h','dzt'),('d','dzw'),('z','zt')))
              and area==np.sum(original['area_t'][2:4,2:4]), 'native geometry and four-column area')
        limit = np.minimum(-original['zw']+original['dzw']/2, original['ht'][2,2]+original['zw']).astype(LD)
        width = d.copy(); width[-1] /= 2
        wv, volume = area*width, area*h
        initial_bank = rho*np.sum(states[0,4]*wv)
        totals = dict(PE_gain_J=LD(0), TKE_heat_J=LD(0), BE_heat_J=LD(0), physical_shear_J=LD(0),
                      KE_change_J=LD(0), actual_mixing_work_J=LD(0), independent_recovery_bound_J=LD(0))
        maximum_cap = maximum_factor = maximum_root = maximum_pe_error = maximum_bank_error = 0.
        maximum_matrix_error = maximum_exponential_error = 0.
        cap_steps = 0
        for step in range(count):
            before, after = states[step:step+2]
            nominal, gamma, kappa, mean, source = auxiliary[step]
            energy, buoyancy = before[4:]
            raw_length = np.sqrt(2*energy)/np.sqrt(np.maximum(LD('1e-12'), buoyancy))
            length = np.maximum(LD(settings['mxl_min']), np.minimum(raw_length, limit))
            expected_nominal = np.minimum(LD(settings['kappaM_max']), LD(settings['c_k'])*length*np.sqrt(energy))
            check(np.allclose(nominal, expected_nominal, rtol=1e-12, atol=0)
                  and np.allclose(gamma, LD(settings['c_eps'])*np.sqrt(energy)/length, rtol=1e-12, atol=0), 'incoming constitutive rates')
            cap_fraction = float(np.max(raw_length[:-1]/limit[:-1]))
            maximum_cap = max(maximum_cap, cap_fraction); cap_steps += int(cap_fraction>=1)
            check(np.max(expected_nominal)<LD(settings['kappaM_max']), 'inactive viscosity ceiling')
            check(np.allclose(kappa[:-1], nominal[:-1]*mean[:-1]/energy[:-1], rtol=1e-11, atol=0)
                  and kappa[-1]==nominal[-1], 'joint mean coefficient and boundary normalization')
            maximum_factor = max(maximum_factor, float(np.max(kappa[:-1]/nominal[:-1])))
            m = solver['matrix'](kappa, h, d, dt)
            for field in range(4):
                reference = solver['solve'](m, before[field])
                check(np.allclose(after[field], reference, rtol=1e-12, atol=1e-11), 'independent dense momentum/tracer solve')
                maximum_matrix_error = max(maximum_matrix_error, float(np.max(abs(m@after[field]-before[field]))))
            n = g*(bt*np.diff(after[0])-bs*np.diff(after[1]))/d[:-1]
            check(np.min(n)>0 and np.allclose(after[5], np.r_[n,n[-1]], rtol=1e-11, atol=1e-14), 'updated stable linear EOS')
            p = np.r_[kappa[:-1]*np.sum((np.diff(after[2:4],axis=1)/d[:-1])**2, axis=0), LD(0)]
            check(np.allclose(source,p,rtol=1e-12,atol=1e-18), 'physical new-gradient shear')
            loss = gamma + np.r_[nominal[:-1]*n/energy[:-1], LD(0)]
            for i in range(4):
                generator = np.array([[-loss[i]*dt,0,p[i]*dt],[1,0,0],[0,0,0]],dtype=float)
                endpoint, time_mean = (expm(generator)@np.array([energy[i],0,1],dtype=float))[:2]
                check(np.isclose(after[4,i],endpoint,rtol=1e-11,atol=1e-16)
                      and np.isclose(mean[i],time_mean,rtol=1e-11,atol=1e-16), 'independent production matrix exponential')
                maximum_exponential_error = max(maximum_exponential_error,float(abs(after[4,i]-endpoint)),float(abs(mean[i]-time_mean)))
            work = np.r_[dt*kappa[:-1]*n,LD(0)]
            heat = dt*gamma*mean
            bank_error = float(np.max(abs(energy+dt*p-after[4]-work-heat))/np.max(energy+dt*p))
            check(bank_error<=500*np.finfo(float).eps, 'per-interface bank identity')
            maximum_bank_error = max(maximum_bank_error, bank_error)
            check(np.min(after[4])>=0 and np.min(mean)>=0 and np.min(work)>=0 and np.min(heat)>=0, 'positive energy work heat')
            pe0 = g*rho*np.sum((-bt*(before[0]-LD(constants['theta0']))+bs*(before[1]-LD(constants['S0'])))*volume*z)
            pe = g*rho*np.sum((-bt*(after[0]-before[0])+bs*(after[1]-before[1]))*volume*z)
            ke0, ke1 = (rho/2*np.sum(x[2:4]**2*volume) for x in (before,after))
            dk = rho/2*np.sum((after[2:4]-before[2:4])*(after[2:4]+before[2:4])*volume)
            be = rho/2*np.sum((after[2:4]-before[2:4])**2*volume)
            e0,e1 = (rho*np.sum(x[4]*wv) for x in (before,after))
            de = rho*np.sum((after[4]-before[4])*wv)
            shear_j,work_j,heat_j = (rho*np.sum(x*wv) for x in (dt*p,work,heat))
            bound = LD(500)*LD(np.finfo(float).eps)*(abs(ke0)+abs(ke1)+abs(pe0)+abs(pe0+pe)+abs(e0)+abs(e1)+abs(shear_j)+abs(work_j)+abs(be)+abs(heat_j)+1)
            pe_error = float(abs(pe-work_j)); maximum_pe_error=max(maximum_pe_error,pe_error)
            check(pe_error<=primary['unchanged_criteria']['PE_work_absolute_recovery_J'], 'original absolute PE work bound')
            check(abs(dk+shear_j+be)<=bound and abs(dk+pe+de+be+heat_j)<=bound, 'complete physical energy and momentum recovery')
            for field in range(2):
                check(abs(np.sum((after[field]-before[field])*volume))<=LD('1e-12')*max(abs(np.sum(before[field]*volume)),1), 'tracer inventory')
            maximum_root=max(maximum_root,float(a['residuals'][step]))
            for key,value in zip(totals,(pe,heat_j,be,shear_j,dk,work_j,bound),strict=True):
                totals[key] += value
            result['pairs_checked'] += 1
        check(maximum_root<=1e-10, 'saved root maximum')
        endpoint_pe = g*rho*np.sum((-bt*(states[-1,0]-states[0,0])+bs*(states[-1,1]-states[0,1]))*volume*z)
        check(abs(endpoint_pe-totals['PE_gain_J'])<=count*LD(primary['unchanged_criteria']['PE_work_absolute_recovery_J']), 'endpoint PE telescoping')
        allocation = {n:float(v) for n,v in totals.items()}
        allocation.update(initial_bank_J=float(initial_bank),remaining_TKE_J=float(rho*np.sum(states[-1,4]*wv)),PE_gain_J=float(endpoint_pe))
        allocations.append(allocation)
        result['levels'].append(dict(steps=count,allocation=allocation,maximum_internal_cap_fraction=maximum_cap,
            internal_cap_steps=cap_steps,maximum_active_mean_factor=maximum_factor,maximum_root_residual=maximum_root,
            maximum_PE_work_error_J=maximum_pe_error,maximum_bank_relative_error=maximum_bank_error,
            maximum_matrix_equation_error=maximum_matrix_error,maximum_exponential_error=maximum_exponential_error,
            maximum_relative_buoyancy_change=float(np.max(abs(states[:,5,:-1]/states[0,5,:-1]-1)))))
    decision=gate_scope['gates'](allocations[:3],allocations[-1])
    decision['scope']='Separate homogeneous four-layer column screening only. Native binding and all145field integration remain unverified.'
    source_results=[]
    for name in ('physical_shear_J','KE_change_J'):
        d0,d1=(abs(LD(allocations[i+1][name])-LD(allocations[i][name])) for i in (0,1))
        f0=sum(LD(r['independent_recovery_bound_J']) for r in allocations[:2]);f1=sum(LD(r['independent_recovery_bound_J']) for r in allocations[1:3])
        resolved=bool(d0>f0 and d1>f1);order=float(np.log2(d0/d1)) if resolved else None
        passed=bool(d1<=LD('.01')*initial_bank and (not resolved or order>=.8))
        source_results.append(dict(quantity=name,fine_difference_initial_bank_fraction=float(d1/initial_bank),observed_order=order,passed=passed))
    result.update(status='verified',temporal_gates=decision,source_transfer_gates=dict(passed=all(r['passed'] for r in source_results),comparisons=source_results),
                  producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'])
    result['decision']='Independent column equations and energy recovery verified. '+('Original column temporal/source gates pass; admit only smallest native joint mechanism test.' if decision['passed'] and result['source_transfer_gates']['passed'] else 'Original column temporal/source gates fail; native binding is not admitted. Identify remaining discretization error before further integration.')
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2,default=lambda value: value.item())+'\n')
print(json.dumps({n:result.get(n) for n in ('status','checks','pairs_checked','seconds','error')}),flush=True)
