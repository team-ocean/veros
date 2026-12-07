"""Independent full-carry reconstruction of native midpoint production."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.linalg import expm

B=Path(__file__).resolve().parent
SP=B/'native-midpoint-production-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-midpoint-production-saved-v1.json'
assert not OUT.exists()
START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,cases=[],native_pairs_checked=0,new_native_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:
        return {n:data[n] for n in data.files}


def check(condition,name):
    result['checks']+=1
    assert bool(condition),name


def functions(item,names,scope):
    path=checked(item)
    nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen independent functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)


def column_oracle(item):
    path=checked(item);source=path.read_text()
    # Native sqrt(E) products use the established constitutive roundoff tolerance.
    expression="k[-1]==LD(float(settings['c_k']*np.sqrt(2/float(before[5,-1]))*float(before[4,-1])))"
    check(source.count(expression)==1,'isolated inactive-boundary normalization adaptation')
    source=source.replace(expression,"np.isclose(k[-1],LD(float(settings['c_k']*np.sqrt(2/float(before[5,-1]))*float(before[4,-1]))),rtol=1e-12,atol=0)")
    nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='audit']
    check(len(nodes)==1,'one unchanged physical column audit')
    scope=dict(np=np,LD=LD,expm=expm,check=check)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    return scope['audit']


def audit_native(a,b,settings,credited,solver,source_oracle,audit_column,constants,pe_bound):
    t0,t1=int(a['tau']),int(b['tau']);dt=LD(settings['dt_tracer'])
    check(a.keys()==b.keys() and len(a)==145 and all(a[n].shape==b[n].shape and a[n].dtype==b[n].dtype and np.isfinite(b[n]).all() for n in a),'complete finite145field carry')
    check(float(b['time']-a['time'])==float(dt) and int(b['itt'])==int(a['itt'])+1,'exact native clocks')
    check(int(b['tau'])==int(a['taup1']) and int(b['taum1'])==int(a['tau']) and int(b['taup1'])==int(a['taum1']),'history rotation')
    check(int(b['carry_failure_code'])==0 and int(b['carry_failed_iteration'])==-1,'native status')
    check(all(np.array_equal(a[n],b[n]) for n in ('dzt','dzw','zt','zw','area_t','area_u','area_v','maskT','maskU','maskV','maskW','kbot','ht')),'fixed native geometry')
    check(all(np.array_equal(a[n],b[n]) for n in a if n.startswith('diagnostic_')),'disabled diagnostics preserved')
    check(all(np.array_equal(a[n][...,t0],b[n][...,t0]) for n in ('temp','salt','u','v','tke','Nsqr')),'incoming physical slots preserved')
    midpoint=b.copy()
    for name in ('u','v'):
        midpoint[name]=b[name].astype(LD).copy()
        midpoint[name][...,t1]=.5*(a[name][...,t0].astype(LD)+b[name][...,t1].astype(LD))
    physical=source_oracle(midpoint)
    region=(slice(2,4),slice(2,4))
    check(np.allclose(physical[region],credited[region],rtol=1e-12,atol=1e-18),'independent midpoint staggered source and interpolation')
    check(np.allclose(physical[region],b['K_diss_v'][region],rtol=1e-12,atol=1e-18),'friction and actual post-pressure source parity')
    check(np.all(b['tke_surf_corr']==0) and np.all(b['P_diss_nonlin']==0),'no clipping or spurious nonlinear work')
    h,d,z,zw=(a[n].astype(LD) for n in ('dzt','dzw','zt','zw'))
    metrics=[]
    for x in range(2,4):
        for y in range(2,4):
            before=np.stack([a[n][x,y,:,t0] for n in ('temp','salt','u','v','tke','Nsqr')]).astype(LD)
            after=np.stack([b[n][x,y,:,t1] for n in ('temp','salt','u','v','tke','Nsqr')]).astype(LD)
            nmid=.5*(before[5]+after[5])
            gamma=LD(settings['c_eps'])*np.sqrt(nmid/2)
            mean=b['tke_diss'][x,y].astype(LD)/gamma
            k=b['kappaM'][x,y].astype(LD)
            check(np.array_equal(b['kappaM'][x,y],b['kappaH'][x,y]) and np.all(b['Prandtlnumber'][x,y]==1),'common mean coefficient and Prandtl1')
            aux=np.stack((k,nmid,gamma,mean,physical[x,y]))
            limit=np.minimum(-zw+d/2,LD(a['ht'][x,y])+zw)
            geometry=(h,d,z,limit,LD(a['area_t'][x,y]))
            metric=audit_column(before,after,aux,dt,geometry,settings,constants,solver,pe_bound)
            metrics.append(metric)
            length=np.maximum(LD(settings['mxl_min']),np.minimum(np.sqrt(2*before[4])/np.sqrt(np.maximum(LD('1e-12'),before[5])),limit))
            check(np.allclose(length,b['mxl'][x,y],rtol=1e-12,atol=0) and np.allclose(np.sqrt(before[4]),b['sqrttke'][x,y],rtol=1e-12,atol=0),'incoming native constitutive diagnostics')
            work=np.r_[k[:-1]*nmid[:-1],LD(0)]
            check(np.allclose(b['P_diss_v'][x,y],work,rtol=1e-12,atol=1e-18),'native midpoint potential-energy work diagnostic')
            for field,name in enumerate(('temp','salt','u','v')):
                if name in ('temp','salt'):
                    tendency=b['d'+name][x,y,:,t0]
                    diagnostic=b['d'+name+'_vmix'][x,y]
                else:
                    tendency=b['d'+name][x,y,:,t0]
                    diagnostic=b['d'+name+'_mix'][x,y]
                check(np.max(abs(tendency))*dt<=1e-11,'no extra advection or pressure tendency '+name)
                check(np.allclose(dt*diagnostic,after[field]-before[field],rtol=1e-11,atol=1e-11),'actual native mixing tendency '+name)
            rho=LD(constants['rho0'])*(-LD(constants['betaT'])*(after[0]-LD(constants['theta0']))+LD(constants['betaS'])*(after[1]-LD(constants['S0'])))
            check(np.allclose(b['rho'][x,y,:,t1],rho,rtol=1e-11,atol=1e-13),'native EOS density')
    names=('initial_bank_J','remaining_TKE_J','PE_gain_J','TKE_heat_J','physical_shear_J','actual_mixing_work_J','KE_change_J','BE_heat_J','independent_recovery_bound_J')
    summary={n:float(sum(LD(r[n]) for r in metrics)) for n in names}
    summary.update(maximum_bank_relative_error=max(r['bank_relative_error'] for r in metrics),maximum_root_residual=max(r['root_residual'] for r in metrics),maximum_internal_cap_fraction=max(r['maximum_internal_cap_fraction'] for r in metrics))
    check(abs(summary['PE_gain_J']-summary['actual_mixing_work_J'])<=pe_bound,'original full-native absolute PE recovery')
    residual=summary['KE_change_J']+summary['PE_gain_J']+summary['remaining_TKE_J']-summary['initial_bank_J']+summary['TKE_heat_J']
    check(abs(residual)<=summary['independent_recovery_bound_J'],'full native KE PE TKE heat budget')
    summary['energy_residual_J']=residual
    width=d.copy();width[-1]/=2;wv=a['area_t'][region].astype(LD)[...,None]*width
    wrong=source_oracle(b)
    wrong_credit=LD(settings['rho_0'])*dt*np.sum((wrong[region]-physical[region])*wv)
    summary['endpoint_gradient_clock_credit_error_J']=float(wrong_credit)
    summary['endpoint_gradient_clock_error_recovery_ratio']=float(abs(wrong_credit)/summary['independent_recovery_bound_J'])
    cfl=max(float(np.max(abs(b[name][2:4,2:4,:,t1]))*dt/LD(a['dxt'][2])) for name in ('u','v'))
    check(cfl<=.5 and np.max(abs(b['w'][2:4,2:4,:,t1]))<=1e-11,'homogeneous native flow CFL and continuity')
    summary['momentum_CFL']=cfl
    return summary


try:
    checked(SPEC['producer'])
    parent=json.loads(checked(SPEC['parent']).read_text());checked(parent['producer'])
    primary=json.loads(checked(parent['specification']).read_text())
    check(parent['status']=='measured' and parent['native_steps']==2 and parent['stage']=='complete','two complete native midpoint cases')
    for item in primary['native_sources']:checked(item)
    for name in ('policy','primitive','simulation_helper','carry_helper'):checked(primary[name])
    solver=dict(np=np,LD=LD);functions(SPEC['solver'],{'matrix','solve'},solver)
    source=dict(np=np,LD=LD);functions(SPEC['solver'],{'shear_source'},source)
    audit_column=column_oracle(SPEC['column_audit'])
    constants={};eos=checked(SPEC['eos'])
    for node in ast.parse(eos.read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),str(eos),'eval'),{},constants)
    reference=json.loads(checked(primary['reference']).read_text())
    column_pilot=json.loads(checked(primary['column_pilot']).read_text());pilot=read(column_pilot['pilot_trajectory'])
    for case in parent['cases']:
        a,b=read(case['initial']),read(case['endpoint'])
        original=next(r for r in reference['cases'] if r['label']==case['label'])
        frozen=read(original['initial'])
        check(a.keys()==frozen.keys() and all(np.array_equal(a[n],frozen[n]) for n in a),'exact frozen native initial carry')
        check(case['settings']==original['settings'],'same original native settings')
        for name in ('runtime','versions','native_extensions','cpu_affinity'):
            check(case['provenance'][name]==original['provenance'][name],'compatible native runtime '+name)
        summary=audit_native(a,b,case['settings'],read(case['credited_source'])['rate'],solver,source['shear_source'],audit_column,constants,LD(primary['unchanged_criteria']['PE_work_absolute_recovery_J']))
        expected=pilot['states'][6 if case['label']=='zero_shear' else 0,1]
        for index,name in enumerate(('temp','salt','u','v','tke','Nsqr')):
            tolerance=1e-15 if name=='tke' else 1e-14 if name=='Nsqr' else 1e-11
            check(np.allclose(b[name][2:4,2:4,:,int(b['tau'])],expected[index],rtol=1e-11,atol=tolerance),'frozen midpoint column endpoint '+name)
        if case['label']=='zero_shear':
            check(summary['physical_shear_J']==0 and summary['KE_change_J']==0,'native zero-source control')
        else:
            check(summary['physical_shear_J']>0 and summary['endpoint_gradient_clock_error_recovery_ratio']>=100,'wrong source-clock error independently detectable')
        result['cases'].append(dict(label=case['label'],summary=summary,initial=case['initial'],endpoint=case['endpoint']))
        result['native_pairs_checked']+=1
    guard=json.loads(checked(SPEC['parent_guard']).read_text())
    check('status' not in guard and 'stop_reason' not in guard,'clean native guard')
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
                  decision='Native midpoint momentum/tracer/source/energy mechanism matches the independently verified column in both cases, with complete finite carries and no extra pressure/advection work. Admit separately specified native full-hour accuracy validation; derivatives/global adoption remain open.')
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','checks','native_pairs_checked','seconds','error')}),flush=True)
