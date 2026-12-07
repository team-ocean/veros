"""Independent coarse root-failure attribution and bounded iteration replay."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.linalg import expm

B=Path(__file__).resolve().parent
SP=B/'native-midpoint-coarse-solver-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-midpoint-coarse-solver-v1.json'
assert not OUT.exists()
START=time.perf_counter();LD=np.longdouble
report=dict(status='running',checks=0,column_map_calls=0,new_native_steps=0,AD_calls=0)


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


try:
    parent=json.loads(checked(SPEC['parent']).read_text())
    check(parent['status']=='measured' and parent['native_steps']==1,'one captured coarse native step')
    primary=json.loads(checked(parent['specification']).read_text())
    case=parent['cases'][0];settings=case['settings'];a,b=read(case['initial']),read(case['endpoint'])
    check(len(a)==len(b)==145 and all(np.isfinite(v).all() for v in b.values()),'finite complete coarse carries')
    t0,t1=int(a['tau']),int(b['tau']);dt=LD(settings['dt_mom'])
    check(dt==3600 and float(b['time']-a['time'])==3600,'coarse native clock')
    scope=dict(np=np,LD=LD)
    path=checked(SPEC['independent_solver'])
    nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'matrix','solve','shear_source'}]
    check(len(nodes)==3,'independent native dense/source functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    mid=b.copy()
    for name in ('u','v'):
        mid[name]=b[name].astype(LD).copy();mid[name][...,t1]=.5*(a[name][...,t0].astype(LD)+b[name][...,t1].astype(LD))
    source=scope['shear_source'](mid)
    check(np.allclose(source[2:4,2:4],read(case['credited_source'])['rate'][2:4,2:4],rtol=1e-12,atol=1e-18),'correct coarse midpoint source')
    root_error=bank_error=0.
    for x in range(2,4):
        for y in range(2,4):
            k=b['kappaM'][x,y].astype(LD)
            n=.5*(a['Nsqr'][x,y,:,t0].astype(LD)+b['Nsqr'][x,y,:,t1].astype(LD))
            gamma=LD(settings['c_eps'])*np.sqrt(n/2)
            mean=b['tke_diss'][x,y].astype(LD)/gamma
            target=LD(settings['c_k'])*np.sqrt(2/n)*mean
            root_error=max(root_error,float(np.max(abs(k[:-1]-target[:-1])/k[:-1])))
            energy=a['tke'][x,y,:,t0].astype(LD);endpoint=b['tke'][x,y,:,t1].astype(LD)
            work=dt*np.r_[k[:-1]*n[:-1],LD(0)];heat=dt*b['tke_diss'][x,y].astype(LD)
            bank_error=max(bank_error,float(np.max(abs(energy+dt*source[x,y]-endpoint-work-heat))/np.max(energy+dt*source[x,y])))
            loss=gamma+np.r_[LD(settings['c_k'])*np.sqrt(2/n[:-1])*n[:-1],LD(0)]
            for i in range(4):
                generator=np.array([[-loss[i]*dt,0,source[x,y,i]*dt],[1,0,0],[0,0,0]],dtype=float)
                expected=expm(generator)@np.array([energy[i],0,1],dtype=float)
                check(np.isclose(endpoint[i],expected[0],rtol=1e-11,atol=1e-16) and np.isclose(mean[i],expected[1],rtol=1e-11,atol=1e-16),'coarse bank moments faithful at supplied coefficient')
            m=scope['matrix'](k,a['dzt'],a['dzw'],dt/2)
            for name in ('temp','salt','u','v'):
                old=a[name][x,y,:,t0].astype(LD);new=b[name][x,y,:,t1].astype(LD)
                check(np.allclose(new,scope['solve'](m,2*old-m@old),rtol=1e-12,atol=1e-11),'coarse CN equations at supplied coefficient')
    report.update(native_root_relative_error=root_error,native_bank_relative_error=bank_error)
    check(root_error>1e-10 and bank_error>500*np.finfo(float).eps,'coarse solver failure independently confirmed')
    h,d=a['dzt'],a['dzw']
    initial=np.stack([a[n][2,2,:,t0] for n in ('temp','salt','u','v','tke','Nsqr')])
    energy=initial[4];nominal=settings['c_k']*np.sqrt(2/initial[5])*energy

    def target(factor):
        report['column_map_calls']+=1
        k=nominal*np.r_[factor,1.]
        m=np.eye(4)
        for i in range(3):
            delta=float(dt)/2*k[i]/d[i]
            m[i,i]+=delta/h[i];m[i,i+1]-=delta/h[i]
            m[i+1,i]-=delta/h[i+1];m[i+1,i+1]+=delta/h[i+1]
        fields=np.linalg.solve(m,2*initial[:4].T-m@initial[:4].T).T
        nnew=settings['grav']*(1.67e-4*np.diff(fields[0])-.78e-3*np.diff(fields[1]))/d[:-1]
        nmid=.5*(initial[5]+np.r_[nnew,nnew[-1]])
        coef=settings['c_k']*np.sqrt(2/nmid)
        gamma=settings['c_eps']*np.sqrt(nmid/2)
        p=np.r_[k[:-1]*np.sum((np.diff(.5*(initial[2:4]+fields[2:4]),axis=1)/d[:-1])**2,axis=0),0.]
        q=float(dt)*(gamma+np.r_[coef[:-1]*nmid[:-1],0.])
        phi=-np.expm1(-q)/q;psi=(1-phi)/q
        mean=energy*phi+float(dt)*p*psi
        return coef[:-1]*mean[:-1]/nominal[:-1]

    column=json.loads(checked(SPEC['column']).read_text());coarse=next(r for r in column['levels'] if r['steps']==1)
    reference=read(coarse['trajectory']);solution=reference['auxiliary'][0,0,:-1]/nominal[:-1]
    check(np.max(abs(target(solution)-solution))<=1e-12,'replay map has verified column fixed point')
    epsilon=1e-5
    jac=np.column_stack([(target(solution+epsilon*np.eye(3)[i])-target(solution-epsilon*np.eye(3)[i]))/(2*epsilon) for i in range(3)])
    factor=np.ones(3);history=[factor.copy()];residuals=[];first=None
    for index in range(512):
        next_factor=target(factor);residual=float(np.max(abs(next_factor-factor)))
        residuals.append(residual)
        if first is None and residual<=1e-14:first=index
        factor=next_factor;history.append(factor.copy())
    check(first is not None and np.max(abs(factor-solution))<=1e-12,'bounded replay converges to independent coarse root')
    selected=32
    while selected<2*first:selected*=2
    check(selected<=512,'bounded selected iteration count')
    native_factor=b['kappaM'][2,2,:-1]/nominal[:-1]
    check(np.allclose(history[32],native_factor,rtol=1e-11,atol=1e-13),'32iteration replay reproduces native defective coefficient')
    report.update(status='verified_failure',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
        iteration_residuals=residuals,iteration_factors=np.asarray(history).tolist(),
        local_iteration_spectral_radius=float(np.max(abs(np.linalg.eigvals(jac)))),first_iteration_residual_below_1e_14=first,
        selected_coarse_iterations=selected,
        decision='Native coarse CN equations/source/bank moments are faithful at the supplied coefficient, but32fixed-point iterations truncate the coupled root. The saved replay reproduces that coefficient and converges to the independently verified column root. Admit a separately versioned iteration-budget repair, keeping32iterations at original fine levels and all physical equations/criteria unchanged.')
except Exception as error:
    report.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
report['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({n:report.get(n) for n in ('status','checks','column_map_calls','selected_coarse_iterations','seconds','error')}),flush=True)
