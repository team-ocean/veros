"""Separate local constitutive-rate and backward-Euler gradient defects."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

B=Path(__file__).resolve().parent
SP=B/'continuous-production-local-defect-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'continuous-production-local-defect-v1.json'
assert not OUT.exists()
START=time.perf_counter()
report=dict(status='running',checks=0,cases=[],column_steps=0,continuous_solves=0,new_native_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def check(condition,name):
    report['checks']+=1
    assert bool(condition),name


def constitutive(fields):
    n=g*(bt*np.diff(fields[0])-bs*np.diff(fields[1]))/d[:-1]
    n=np.r_[n,n[-1]]
    a=settings['c_k']*np.sqrt(2/n)
    gamma=settings['c_eps']*np.sqrt(n/2)
    return a*fields[4],gamma,n


def physical(fields):
    viscosity,gamma,n=constitutive(fields)
    tendency=np.zeros_like(fields)
    for field in range(4):
        flux=viscosity[:-1]*np.diff(fields[field])/d[:-1]
        tendency[field]=np.diff(np.r_[0,flux,0])/h
    gradient=np.diff(fields[2:4],axis=1)/d[:-1]
    production=np.r_[viscosity[:-1]*np.sum(gradient**2,axis=0),0.]
    work=np.r_[viscosity[:-1]*n[:-1],0.]
    heat=gamma*fields[4]
    tendency[4]=production-work-heat
    return tendency,np.stack((production,work,heat))


def rhs(time,value):
    tendency,transfers=physical(value[:20].reshape(5,4))
    return np.r_[tendency.ravel(),transfers.ravel()]


try:
    checked(SPEC['producer'])
    check(json.loads(checked(SPEC['verification']).read_text())['status']=='verified','verified column prerequisite')
    column_report=json.loads(checked(SPEC['parent']).read_text())
    primary=json.loads(checked(column_report['specification']).read_text())
    native=json.loads(checked(primary['native_parent']).read_text())
    settings=native['levels'][0]['settings']
    with np.load(checked(SPEC['trajectory']),allow_pickle=False) as data:
        states=data['states'];h=data['h'];d=data['d'];z=data['z'];limit=data['limit'];area=float(data['area_sum'])
    constants={};eos=checked(SPEC['eos'])
    for node in ast.parse(eos.read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),str(eos),'eval'),{},constants)
    g,bt,bs,rho=settings['grav'],constants['betaT'],constants['betaS'],settings['rho_0']
    helper=checked(column_report['producer'])
    names={'matrix','coefficients','moments','updated_buoyancy','advance'}
    nodes=[n for n in ast.parse(helper.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen tested column mechanism')
    scope=dict(np=np,root=root,h=h,d=d,limit=limit,settings=settings)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(helper),'exec'),scope)
    width=d.copy();width[-1]/=2
    weights=rho*area*width
    for anchor in SPEC['anchor_seconds']:
        state=states[round(anchor/(3600/1024))]
        fields=state[:5]
        velocity,gamma,n=constitutive(fields)
        length=np.sqrt(2*fields[4]/n)
        check(np.all(n>1e-12) and np.all(fields[4]>0) and np.all(length<limit)
              and np.all(length>settings['mxl_min']) and np.max(velocity)<settings['kappaM_max'], 'uncapped smooth constitutive scope')
        flow,transfer=physical(fields)
        ndot=g*(bt*np.diff(flow[0])-bs*np.diff(flow[1]))/d[:-1]
        ndot=np.r_[ndot,ndot[-1]]
        gradient=np.diff(fields[2:4],axis=1)/d[:-1]
        gradient_dot=np.diff(flow[2:4],axis=1)/d[:-1]
        G=np.r_[np.sum(gradient**2,axis=0),0.]
        Gdot=np.r_[2*np.sum(gradient*gradient_dot,axis=0),0.]
        active=np.array([1.,1.,1.,0.])
        # Coefficients of dt^2 in integrated (production, work, heat) defects.
        rate=np.stack((.25*velocity*G*ndot/n,.25*velocity*ndot*active,-.25*gamma*fields[4]*ndot/n))
        backward=np.stack((.5*velocity*Gdot,.5*velocity*ndot*active,np.zeros(4)))
        predicted=rate+backward
        eps=1e-20
        perturbed=constitutive(fields+1j*eps*flow)
        adot=np.imag(perturbed[0]/(fields[4]+1j*eps*flow[4]))/eps
        gamma_dot=np.imag(perturbed[1])/eps
        check(np.allclose(adot,-.5*(velocity/fields[4])*ndot/n,rtol=1e-12,atol=1e-18)
              and np.allclose(gamma_dot,.5*gamma*ndot/n,rtol=1e-12,atol=1e-18), 'independent complex directional constitutive derivatives')
        for dt in SPEC['local_dt_seconds']:
            endpoint,aux,residual=scope['advance'](state,dt,True)
            report['column_steps']+=1
            y0=np.r_[fields.ravel(),np.zeros(12)]
            references=[]
            for method in ('DOP853','Radau'):
                sol=solve_ivp(rhs,(0,dt),y0,method=method,rtol=2.5e-13,
                              atol=np.r_[np.full(16,1e-14),np.full(16,1e-22)])
                check(sol.success,'continuous reference '+method)
                references.append(sol.y[:,-1]);report['continuous_solves']+=1
            reference=references[0]
            reference_transfers=reference[20:].reshape(3,4)
            observed_transfers=np.stack((dt*aux[4],np.r_[dt*aux[2,:-1]*endpoint[5,:-1],0.],dt*aux[1]*aux[3]))
            defect=observed_transfers-reference_transfers
            endpoint_defect=endpoint[4]-reference[16:20]
            predicted_endpoint=predicted[0]-predicted[1]-predicted[2]
            rate_endpoint=rate[0]-rate[1]-rate[2]
            backward_endpoint=backward[0]-backward[1]-backward[2]
            uncertainty=max(np.linalg.norm((references[0][16:20]-references[1][16:20])*weights),
                            np.linalg.norm((references[0][20:]-references[1][20:]).reshape(3,4)*weights))
            signal=np.linalg.norm(endpoint_defect*weights)
            check(signal>100*max(uncertainty,1e-8),'local defect resolved against independent reference uncertainty')
            relative_error=float(np.linalg.norm((endpoint_defect-dt**2*predicted_endpoint)*weights)/signal)
            check(relative_error<=SPEC['maximum_relative_leading_defect_error'],'leading bank defect accounts for measured local error')
            for solution in references:
                change=solution[16:20]-fields[4]
                transfers=solution[20:].reshape(3,4)
                check(np.linalg.norm((change-transfers[0]+transfers[1]+transfers[2])*weights)
                      <=1e-11*np.linalg.norm(fields[4]*weights),'continuous per-interface energy identity')
            report['cases'].append(dict(anchor_seconds=anchor,dt_seconds=dt,root_residual=residual,
                continuous_reference_uncertainty_J=float(uncertainty),local_bank_defect_norm_J=float(signal),
                leading_prediction_relative_error=relative_error,
                measured_transfer_defects_J=(defect*weights).tolist(),
                leading_rate_transfer_defects_J=(dt**2*rate*weights).tolist(),
                leading_backward_Euler_transfer_defects_J=(dt**2*backward*weights).tolist(),
                measured_bank_defect_J=(endpoint_defect*weights).tolist(),
                leading_rate_bank_defect_J=(dt**2*rate_endpoint*weights).tolist(),
                leading_backward_Euler_bank_defect_J=(dt**2*backward_endpoint*weights).tolist(),
                backward_Euler_to_rate_bank_defect_norm_ratio=float(np.linalg.norm(backward_endpoint*weights)/np.linalg.norm(rate_endpoint*weights))))
    check(report['column_steps']==6 and report['continuous_solves']==12,'complete declared local calculation')
    report.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
                  decision='Local timing contributions resolved against two continuous ODE solvers. Interpret ratios across saved anchors before selecting a time-centering formulation; no native or full-hour accuracy claim follows.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({n:report.get(n) for n in ('status','checks','column_steps','continuous_solves','seconds','error')}),flush=True)
