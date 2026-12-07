"""Reconstruct every saved coupled-energy pilot transition independently."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parent
SP = ROOT/'native-finite-energy-coupled-temporal-saved-v1-specification.json'
SPEC = json.loads(SP.read_text())
OUT = ROOT/'native-finite-energy-coupled-temporal-saved-v1.json'
assert not OUT.exists()
START = time.perf_counter()
LD = np.longdouble
report = dict(status='running', checks=[], steps=[], new_model_steps=0, AD_calls=0)


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path']) == item, item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item), allow_pickle=False) as data:
        return {name:data[name] for name in data.files}


def check(condition, name):
    report['checks'].append(dict(name=name, passed=bool(condition)))
    assert condition, name


def audit(a, b, settings, bound, solver):
    """Dense tracer equations, linear EOS and exact per-bank rate identities."""
    t0, t1 = int(a['tau']), int(b['tau'])
    dt, rho, grav = (LD(settings[n]) for n in ('dt_tracer','rho_0','grav'))
    h, d = (a[n].astype(LD) for n in ('dzt','dzw'))
    E = a['tke'][2:4,2:4,:,t0].astype(LD)
    new = b['tke'][2:4,2:4,:,t1].astype(LD)
    actual = b['kappaH'][2:4,2:4].astype(LD)
    nominal = b['kappaM'][2:4,2:4].astype(LD)/LD(settings['Prandtl_tke0'])
    check(np.all(E>0) and np.all(new>=0), 'positive banks')
    check(not np.any(b['u']) and not np.any(b['v']) and not np.any(b['w']), 'unsheared homogeneous tile')
    square = np.sqrt(E)
    length = np.sqrt(LD(2))*square/np.sqrt(np.maximum(LD('1e-12'),a['Nsqr'][2:4,2:4,:,t0].astype(LD)))
    length = np.maximum(LD(settings['mxl_min']),np.minimum(np.minimum(length,-a['zw'].astype(LD)+d/2),a['ht'][2:4,2:4,None].astype(LD)+a['zw'].astype(LD)))
    check(np.allclose(square,b['sqrttke'][2:4,2:4],rtol=1e-12,atol=0), 'independent sqrt energy')
    check(np.allclose(length,b['mxl'][2:4,2:4],rtol=1e-12,atol=0), 'independent mixing length')
    kappa = np.minimum(LD(settings['kappaM_max']),LD(settings['c_k'])*length*square)
    check(np.allclose(kappa,b['kappaM'][2:4,2:4],rtol=1e-12,atol=0), 'independent nominal viscosity')
    for i in range(2):
        for j in range(2):
            matrix = solver['matrix'](actual[i,j],h,d,dt)
            for name in ('temp','salt'):
                x = a[name][i+2,j+2,:,t0].astype(LD)
                y = b[name][i+2,j+2,:,t1].astype(LD)
                check(np.allclose(y,solver['solve'](matrix,x),rtol=1e-12,atol=1e-11),'independent dense tracer '+name)
    T, S = (b[n][2:4,2:4,:,t1].astype(LD) for n in ('temp','salt'))
    N = grav*LD(1024)/rho*(LD('0.000167')*np.diff(T,axis=-1)-LD('0.00078')*np.diff(S,axis=-1))/d[:-1]
    check(np.all(N>=0) and np.allclose(N,b['Nsqr'][2:4,2:4,:-1,t1],rtol=1e-11,atol=1e-14), 'independent buoyancy')
    gamma = LD(settings['c_eps'])*square/length
    q = dt*(gamma[...,:-1]+nominal[...,:-1]*N/E[...,:-1])
    factor = actual[...,:-1]/nominal[...,:-1]
    root_error = float(np.max(abs(factor+np.expm1(-q)/q)))
    check(root_error<=1e-10 and np.all((factor>0)&(factor<1)), 'coupled root residual and strict factors')
    expected = E.copy(); expected[...,:-1]*=np.exp(-q); expected[...,-1]*=np.exp(-dt*gamma[...,-1])
    check(np.allclose(expected,new,rtol=1e-11,atol=0),'independent exponential bank update')
    work = np.zeros_like(E);work[...,:-1]=dt*actual[...,:-1]*N
    heat = dt*b['tke_diss'][2:4,2:4].astype(LD)
    phi = np.ones_like(E);phi[...,:-1]=-np.expm1(-q)/q;phi[...,-1]=-np.expm1(-dt*gamma[...,-1])/(dt*gamma[...,-1])
    check(np.allclose(heat,dt*gamma*E*phi,rtol=1e-11,atol=0),'independent dissipation rate')
    bank_error=float(np.max(abs(E-new-work-heat))/np.max(abs(E)))
    check(bank_error<=500*np.finfo(float).eps and np.min(work)>=0 and np.min(heat)>=0,'per-bank nonnegative budget')
    width=d.copy();width[-1]/=2
    area=a['area_t'][2:4,2:4,None].astype(LD)
    volume=rho*area*width*a['maskW'][2:4,2:4]
    work_j=np.sum(work*volume,dtype=LD)
    difference = -LD('0.000167')*(T-a['temp'][2:4,2:4,:,t0].astype(LD))+LD('0.00078')*(S-a['salt'][2:4,2:4,:,t0].astype(LD))
    pe=grav*LD(1024)*np.sum(difference*h*a['zt'].astype(LD)*area,dtype=LD)
    check(abs(pe-work_j)<=bound,'independent potential energy work')
    for name in ('temp','salt'):
        x=a[name][2:4,2:4,:,t0].astype(LD);y=b[name][2:4,2:4,:,t1].astype(LD)
        check(abs(np.sum((y-x)*area*h,dtype=LD))<=LD('1e-12')*(abs(np.sum(x*area*h,dtype=LD))+1),'tracer inventory '+name)
    return dict(root_maximum_error=root_error,bank_relative_error=bank_error,PE_work_error_J=float(abs(pe-work_j)),
                work_J=float(work_j),heat_J=float(np.sum(heat*volume,dtype=LD)),remaining_bank_J=float(np.sum(new*volume,dtype=LD)),
                initial_bank_J=float(np.sum(E*volume,dtype=LD)),PE_gain_J=float(pe))


def run():
    primary=json.loads(checked(SPEC['primary_spec']).read_text())
    parent=json.loads(checked(SPEC['parent']).read_text())
    check(parent['status']=='measured' and parent['native_steps']==32 and parent['AD_calls']==0,'completed frozen pilot')
    for key in ('producer','policy','simulation_helper'):checked(primary[key])
    check(parent['policy']['helper']==primary['policy'],'exact coupled policy')
    for item in parent['policy']['original_sources']:checked(item)
    previous=json.loads(checked(SPEC['temporal_reference']).read_text())
    history=json.loads(checked(previous['parent']).read_text())
    settings=history['levels'][0]['settings'].copy()
    settings.update(parent['settings'])
    check(settings['tke_mxl_choice']==1 and settings['dt_tracer']==settings['dt_mom']==14.0625 and settings['eq_of_state_type']==1,'same linear EOS physics')
    solver_proof=json.loads(checked(SPEC['independent_solver_verification']).read_text())
    source=checked(solver_proof['producer']);solver=dict(np=np,LD=LD)
    nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'matrix','solve'}]
    check(len(nodes)==2,'frozen independent dense solver')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),solver)
    a=read(parent['initial']);original=read(primary['original_initial'])
    check(len(a)==145 and len(original)==98 and all(np.array_equal(a[n],original[n]) for n in original),'all original initial variables')
    initial=a
    previous_item=parent['initial']
    for index,row in enumerate(parent['steps']):
        check(row['step']==index+1 and row['input']==previous_item,'exact saved chain')
        b=read(row['endpoint'])
        check(a.keys()==b.keys() and all(a[n].shape==b[n].shape and np.isfinite(b[n]).all() for n in a),'full finite carry schema')
        check(float(b['time']-a['time'])==14.0625 and int(b['itt'])==index+1 and int(b['tau'])==int(a['taup1']) and int(b['taum1'])==int(a['tau']),'clocks and slots')
        check(int(b['carry_failure_code'])==0 and int(b['carry_failed_iteration'])==-1,'no carry failure')
        for name in ('dzt','dzw','zt','zw','area_t','maskT','maskU','maskV','maskW','kbot'):
            check(np.array_equal(b[name],initial[name]),'fixed geometry '+name)
        values=audit(a,b,settings,LD(primary['PE_recovery_bound_J']),solver)
        for name,value in row['physical'].items():
            check(np.isclose(values[name],value,rtol=1e-6,atol=1e-7),'producer physical reconstruction '+name)
        report['steps'].append(dict(step=index+1,input=row['input'],endpoint=row['endpoint'],physical=values))
        a=b;previous_item=row['endpoint']
    check(previous_item==parent['final_checkpoint'] and float(a['time'])==450.,'exact pilot endpoint')
    bank=report['steps'][0]['physical']['initial_bank_J']
    sums={n:sum(LD(r['physical'][n]) for r in report['steps']) for n in ('work_J','heat_J','PE_gain_J')}
    remaining=report['steps'][-1]['physical']['remaining_bank_J']
    check(abs(bank-sums['work_J']-sums['heat_J']-remaining)<=LD('1e-12')*bank,'cumulative energy budget')
    report.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
                  independent_solver=ref(source),settings=settings,physical_pairs_checked=32,
                  maximum_root_residual=max(r['physical']['root_maximum_error'] for r in report['steps']),
                  maximum_bank_relative_error=max(r['physical']['bank_relative_error'] for r in report['steps']),
                  maximum_PE_work_error_J=max(r['physical']['PE_work_error_J'] for r in report['steps']),
                  allocation=dict(initial_bank_J=bank,remaining_bank_J=remaining,**{n:float(v) for n,v in sums.items()}),
                  temporal_convergence_established=False,
                  scope='Saved32step unsheared linear-EOS tile; no temporal convergence, global root uniqueness or production adoption. Pilot runtime versions were not recorded; reconstruction is independent of the original JAX execution runtime.',
                  decision='Pilot physical verification passes. A separately budgeted full common-hour refinement can now be considered using measured pilot cost.')


if __name__=='__main__':
    try:
        run()
    except Exception as error:
        report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
    report['seconds']=time.perf_counter()-START
    OUT.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report.get(k) for k in ('status','physical_pairs_checked','seconds','error')}),flush=True)
