"""Independent physical and product reconstruction for midpoint sensitivities."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.linalg import expm

B=Path(__file__).resolve().parent
SP=B/'native-midpoint-ad-preflight-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-midpoint-ad-preflight-saved-v1.json'
assert not OUT.exists()
START=time.perf_counter();LD=np.longdouble
report=dict(status='running',checks=0,physical_endpoints=0,FD_groups_checked=0,derived_allocation_checks=0,
            cases=[],FD_results=[],model_calls=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:return {n:data[n] for n in data.files}


def check(condition,name):
    report['checks']+=1
    assert bool(condition),name


def functions(item,names,scope):
    p=checked(item)
    nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen oracle functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),scope)


def controlled_family(a,z):
    original=baseline_a
    check(a.keys()==original.keys() and len(a)==145,'complete controlled input')
    allowed={'temp','tke','u','rho','Hd','Nsqr'}
    check(all(np.array_equal(a[n],original[n]) for n in a if n not in allowed),'unaffected full-carry control fields')
    h=original['dzt'].astype(LD)
    old=original['temp'].astype(LD)
    mean=np.sum(old*h[None,None,:,None],axis=2,keepdims=True)/np.sum(h)
    temp=old+np.expm1(LD(z[1]))*(old-mean)*original['maskT'][...,None]
    check(np.allclose(a['temp'],temp,rtol=1e-12,atol=1e-12),'centered temperature control')
    check(np.allclose(a['tke'],original['tke'].astype(LD)*np.exp(LD(z[0])),rtol=1e-12,atol=0),'positive energy control')
    check(np.allclose(a['u'],original['u'].astype(LD)*np.exp(LD(z[2])),rtol=1e-12,atol=1e-14),'zonal shear control')
    check(np.allclose(a['Nsqr'],original['Nsqr'].astype(LD)*np.exp(LD(z[1])),rtol=1e-11,atol=1e-14),'buoyancy control')
    anomaly=-LD(constants['betaT'])*(a['temp'].astype(LD)-LD(constants['theta0']))+LD(constants['betaS'])*(a['salt'].astype(LD)-LD(constants['S0']))
    rho=LD(constants['rho0'])*anomaly*a['maskT'][...,None]
    enthalpy=LD(constants['grav'])*a['zt'][None,None,:,None].astype(LD)*anomaly*a['maskT'][...,None]
    check(np.allclose(a['rho'],rho,rtol=1e-11,atol=1e-13) and np.allclose(a['Hd'],enthalpy,rtol=1e-11,atol=1e-12),'controlled linear EOS and enthalpy')


def physical(input_item,endpoint_item,z):
    a,b=read(input_item),read(endpoint_item)
    controlled_family(a,z)
    summary=oracle['audit_native'](a,b,settings,b['K_diss_v'],solver,solver['shear_source'],audit_column,constants,
                                  LD(primary['unchanged_criteria']['PE_work_absolute_recovery_J']))
    t1=int(b['tau']);region=(slice(2,4),slice(2,4))
    nominal=LD(settings['c_k'])*b['mxl'][region].astype(LD)*b['sqrttke'][region].astype(LD)/b['Prandtlnumber'][region].astype(LD)
    factor=b['kappaH'][2:4,2:4,:-1].astype(LD)/nominal[...,:-1]
    values=np.concatenate((b['temp'][2:4,2:4,:,t1].ravel(),(b['salt'][2:4,2:4,:,t1]-35).ravel(),
        (b['tke'][2:4,2:4,:,t1]/1e-6).ravel(),np.asarray(factor,dtype=float).ravel(),
        b['u'][2:4,2:4,:,t1].ravel(),b['v'][2:4,2:4,:,t1].ravel()))
    check(len(values)==92 and np.isfinite(values).all() and np.min(factor)>0,'physical feature reconstruction')
    report['physical_endpoints']+=1
    return values,summary


try:
    checked(SPEC['producer'])
    parent=json.loads(checked(SPEC['parent']).read_text());checked(parent['producer'])
    primary=json.loads(checked(parent['specification']).read_text())
    check(parent['status']=='measured' and parent['native_evaluations']==17 and parent['AD_calls']==4,'complete declared products')
    for item in primary['native_sources']:checked(item)
    for key in ('policy','primitive','simulation_helper','carry_helper'):checked(primary[key])
    check(json.loads(checked(primary['hour_verification']).read_text())['status']=='verified','native-hour prerequisite')
    reference=json.loads(checked(primary['native_reference']).read_text())
    canonical=next(c for c in reference['cases'] if c['label']=='predicted_shear')
    baseline_a,baseline_b=read(parent['baseline_input']),read(parent['baseline_endpoint'])
    for name,actual in (('initial',baseline_a),('endpoint',baseline_b)):
        expected=read(canonical[name]);check(actual.keys()==expected.keys() and all(np.array_equal(actual[n],expected[n]) for n in actual),'exact145field baseline '+name)
    settings=parent['settings'];check(settings==canonical['settings'],'same settings')
    constants={};eos=checked(SPEC['eos'])
    for node in ast.parse(eos.read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),str(eos),'eval'),{},constants)
    solver=dict(np=np,LD=LD);functions(SPEC['solver'],{'matrix','solve','shear_source'},solver)
    oracle=dict(np=np,LD=LD,ast=ast,expm=expm,check=check,checked=checked)
    functions(SPEC['native_audit'],{'column_oracle','audit_native'},oracle)
    audit_column=oracle['column_oracle'](SPEC['column_audit'])
    baseline,baseline_summary=physical(parent['baseline_input'],parent['baseline_endpoint'],np.zeros(3))
    check(np.allclose(baseline,read(parent['baseline_features'])['values'],rtol=1e-12,atol=1e-11),'baseline features')
    report['cases'].append(dict(label='baseline',physical=baseline_summary))
    columns=[]
    for index in range(3):
        p=next(r for r in parent['products'] if r['kind']=='JVP' and r['index']==index);data=read(p['arrays'])
        check(data['tangent'].shape==(92,) and np.isfinite(data['tangent']).all() and np.allclose(data['primal'],baseline,rtol=1e-10,atol=1e-9),'JVP primal replay')
        columns.append(data['tangent'])
    jac=np.stack(columns,axis=1)
    reverse=read(next(r for r in parent['products'] if r['kind']=='VJP')['arrays'])
    check(np.array_equal(reverse['jacobian'],jac) and np.allclose(reverse['primal'],baseline,rtol=1e-10,atol=1e-9)
          and np.allclose(reverse['gradient'],reverse['seed']@jac,rtol=1e-5,atol=1e-9),'complete original transpose criterion')
    report['maximum_transpose_absolute_error']=float(np.max(abs(reverse['gradient']-reverse['seed']@jac)))
    # Project the declared physical outputs onto one-step energy allocations.
    rho,g,bt,bs=(LD(settings['rho_0']),LD(settings['grav']),LD(constants['betaT']),LD(constants['betaS']))
    h=baseline_a['dzt'].astype(LD);width=baseline_a['dzw'].astype(LD).copy();width[-1]/=2
    volume=baseline_a['area_t'][2:4,2:4,None].astype(LD)*h
    wvolume=baseline_a['area_t'][2:4,2:4,None].astype(LD)*width
    zt=baseline_a['zt'].astype(LD)
    t0,t1=int(baseline_a['tau']),int(baseline_b['tau'])
    temp0=baseline_a['temp'][2:4,2:4,:,t0].astype(LD)
    dtemp0=np.zeros((2,2,4,3),dtype=LD);dtemp0[...,1]=temp0-np.sum(temp0*h,axis=-1,keepdims=True)/np.sum(h)
    jt=jac[0:16].reshape(2,2,4,3).astype(LD);js=jac[16:32].reshape(2,2,4,3).astype(LD)
    je=LD('1e-6')*jac[32:48].reshape(2,2,4,3).astype(LD)
    pe=g*LD(constants['rho0'])*np.sum((-bt*(jt-dtemp0)+bs*js)*(volume*zt)[...,None],axis=(0,1,2))
    e0=np.array([baseline_summary['initial_bank_J'],0,0],dtype=LD)
    e1=rho*np.sum(je*wvolume[...,None],axis=(0,1,2))
    ke0=np.zeros(3,dtype=LD);ke1=np.zeros(3,dtype=LD)
    for name,grid,lo,hi in (('u','U',60,76),('v','V',76,92)):
        weight=baseline_a['area_'+name][2:4,2:4,None].astype(LD)*h*baseline_a['mask'+grid][2:4,2:4]
        old=baseline_a[name][2:4,2:4,:,t0].astype(LD);new=baseline_b[name][2:4,2:4,:,t1].astype(LD)
        if name=='u':ke0[2]=rho*np.sum(old**2*weight)
        ke1+=rho*np.sum(new[...,None]*jac[lo:hi].reshape(2,2,4,3).astype(LD)*weight[...,None],axis=(0,1,2))
    source=ke0-ke1;heat=e0+source-pe-e1
    bank=LD(baseline_summary['initial_bank_J'])
    projected=np.stack((pe,source,heat))/bank
    report['allocation_derivatives_per_initial_bank']=np.asarray(projected,dtype=float).tolist()
    report['allocation_derivative_rows']=['PE_gain','physical_shear','TKE_heat']
    for index in range(3):
        for epsilon in (1e-3,3e-4):
            pair=[];allocations=[]
            for sign in (1,-1):
                row=next(r for r in parent['evaluations'] if r['index']==index and r['epsilon']==epsilon and r['sign']==sign)
                saved=read(row['arrays']);controls=np.eye(3)[index]*epsilon*sign
                check(np.array_equal(saved['controls'],controls),'exact original-scale controls')
                values,summary=physical(row['initial'],row['endpoint'],controls)
                check(np.allclose(values,saved['features'],rtol=1e-12,atol=1e-11),'saved physical features')
                pair.append(values);allocations.append(np.array([summary[n] for n in ('PE_gain_J','physical_shear_J','TKE_heat_J')],dtype=LD)/bank)
                report['cases'].append(dict(label=row['label'],physical=summary))
            fd=(pair[0]-pair[1])/(2*epsilon);errors=[];fractions=[]
            for lo,hi in ((0,16),(16,32),(32,48),(48,60),(60,76),(76,92)):
                error=float(np.linalg.norm(fd[lo:hi]-jac[lo:hi,index]));norm=float(np.linalg.norm(jac[lo:hi,index]))
                check(error<=1e-8+.002*norm,'original feature-group finite difference')
                errors.append(error);fractions.append(error/(1e-8+.002*norm));report['FD_groups_checked']+=1
            allocation_fd=(allocations[0]-allocations[1])/(2*LD(epsilon))
            allocation_error=np.abs(allocation_fd-projected[:,index])
            for i in range(3):
                check(allocation_error[i]<=LD('1e-8')+LD('.002')*abs(projected[i,index]),'derived allocation uses original FD criterion')
                report['derived_allocation_checks']+=1
            report['FD_results'].append(dict(control=index,epsilon=epsilon,group_errors=errors,group_criterion_fractions=fractions,
                allocation_FD_per_initial_bank=np.asarray(allocation_fd,dtype=float).tolist(),
                allocation_absolute_errors_per_initial_bank=np.asarray(allocation_error,dtype=float).tolist()))
    check(report['physical_endpoints']==13 and report['FD_groups_checked']==36 and report['derived_allocation_checks']==18,'complete independent coverage')
    guard=json.loads(checked(SPEC['parent_guard']).read_text())
    check('status' not in guard and 'stop_reason' not in guard,'clean resource guard')
    report.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
        decision='Native midpoint one-step JVP/VJP and original-scale FD criteria pass for three controls and92features, with13independently reconstructed physical endpoints. Derived PE/source/heat sensitivities also pass the same FD criterion. Admit separately specified full-hour checkpoint products; no full-hour derivative or broader physical adoption claim.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({n:report.get(n) for n in ('status','checks','physical_endpoints','FD_groups_checked','derived_allocation_checks','seconds','error')}),flush=True)
