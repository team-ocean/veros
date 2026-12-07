"""Independent midpoint column equations, energy and local accuracy checks."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

B=Path(__file__).resolve().parent
SP=B/'centered-production-column-saved-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'centered-production-column-saved-v1.json'
assert not OUT.exists()
START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,cases=[],new_native_steps=0,AD_calls=0)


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
    check(len(nodes)==len(names),'frozen independent functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)


def audit(before,after,aux,dt,geometry,settings,constants,solver,pe_bound):
    before,after,aux=(np.asarray(x,dtype=LD) for x in (before,after,aux))
    h,d,z,limit,area=geometry
    h,d,z,limit=(np.asarray(x,dtype=LD) for x in (h,d,z,limit))
    dt,area=LD(dt),LD(area)
    rho,g,bt,bs=(LD(settings['rho_0']),LD(settings['grav']),LD(constants['betaT']),LD(constants['betaS']))
    k,nmid,gamma,mean,source=aux
    nnew=g*(bt*np.diff(after[0])-bs*np.diff(after[1]))/d[:-1]
    check(np.min(nnew)>0 and np.allclose(after[5],np.r_[nnew,nnew[-1]],rtol=1e-11,atol=1e-14),'stable updated linear EOS')
    n=(before[5]+after[5])/2
    check(np.allclose(nmid,n,rtol=1e-12,atol=1e-16),'midpoint buoyancy')
    a=LD(settings['c_k'])*np.sqrt(2/n)
    check(np.allclose(gamma,LD(settings['c_eps'])*np.sqrt(n/2),rtol=1e-12,atol=0),'midpoint dissipation rate')
    root=float(np.max(abs(k[:-1]-a[:-1]*mean[:-1])/k[:-1]))
    check(root<=1e-10 and k[-1]==LD(float(settings['c_k']*np.sqrt(2/float(before[5,-1]))*float(before[4,-1]))),'joint mean viscosity/diffusivity normalization')
    for energy,buoyancy in ((before[4],before[5]),(mean,n)):
        length=np.sqrt(2*energy/buoyancy)
        check(np.all(length<limit) and np.min(length)>settings['mxl_min'] and np.max(k)<settings['kappaM_max'],'uncapped constitutive scope')
    cap=float(np.max(np.maximum(np.sqrt(2*before[4,:-1]/before[5,:-1]),np.sqrt(2*mean[:-1]/n[:-1]))/limit[:-1]))
    m=solver['matrix'](k,h,d,dt/2)
    for field in range(4):
        rhs=2*before[field]-m@before[field]
        check(np.allclose(after[field],solver['solve'](m,rhs),rtol=1e-12,atol=1e-11),'independent dense Crank-Nicolson equation')
    mid=(before[:4]+after[:4])/2
    p=np.r_[k[:-1]*np.sum((np.diff(mid[2:4],axis=1)/d[:-1])**2,axis=0),LD(0)]
    check(np.allclose(source,p,rtol=1e-12,atol=1e-18),'physical midpoint-gradient shear')
    loss=gamma+np.r_[a[:-1]*n[:-1],LD(0)]
    for i in range(4):
        generator=np.array([[-loss[i]*dt,0,p[i]*dt],[1,0,0],[0,0,0]],dtype=float)
        endpoint,time_mean=(expm(generator)@np.array([before[4,i],0,1],dtype=float))[:2]
        check(np.isclose(after[4,i],endpoint,rtol=1e-11,atol=1e-16) and np.isclose(mean[i],time_mean,rtol=1e-11,atol=1e-16),'independent constant-production moments')
    work=np.r_[dt*k[:-1]*n[:-1],LD(0)];heat=dt*gamma*mean
    bank_error=float(np.max(abs(before[4]+dt*p-after[4]-work-heat))/np.max(before[4]+dt*p))
    check(bank_error<=500*np.finfo(float).eps,'per-interface energy identity')
    check(np.min(after[4])>0 and np.min(mean)>0 and np.min(p)>=0 and np.min(work)>=0 and np.min(heat)>0,'positive banks and transfers')
    width=d.copy();width[-1]/=2;wv=area*width;volume=area*h
    pe0=g*rho*np.sum((-bt*(before[0]-LD(constants['theta0']))+bs*(before[1]-LD(constants['S0'])))*volume*z)
    pe=g*rho*np.sum((-bt*(after[0]-before[0])+bs*(after[1]-before[1]))*volume*z)
    ke0,ke1=(rho/2*np.sum(x[2:4]**2*volume) for x in (before,after))
    dk=rho/2*np.sum((after[2:4]-before[2:4])*(after[2:4]+before[2:4])*volume)
    e0,e1=(rho*np.sum(x[4]*wv) for x in (before,after))
    de=rho*np.sum((after[4]-before[4])*wv)
    shear_j,work_j,heat_j=(rho*np.sum(x*wv) for x in (dt*p,work,heat))
    bound=LD(500)*LD(np.finfo(float).eps)*(abs(ke0)+abs(ke1)+abs(pe0)+abs(pe0+pe)+abs(e0)+abs(e1)+abs(shear_j)+abs(work_j)+abs(heat_j)+1)
    pe_error=float(abs(pe-work_j))
    check(pe_error<=pe_bound and abs(dk+shear_j)<=bound and abs(dk+pe+de+heat_j)<=bound,'complete midpoint KE PE TKE heat recovery')
    for field in range(2):
        check(abs(np.sum((after[field]-before[field])*volume))<=LD('1e-12')*max(abs(np.sum(before[field]*volume)),1),'tracer inventory')
    return dict(initial_bank_J=float(e0),remaining_TKE_J=float(e1),PE_gain_J=float(pe),TKE_heat_J=float(heat_j),
                physical_shear_J=float(shear_j),actual_mixing_work_J=float(work_j),KE_change_J=float(dk),BE_heat_J=0.,
                independent_recovery_bound_J=float(bound),maximum_internal_cap_fraction=cap,root_residual=root,
                bank_relative_error=bank_error,PE_work_error_J=pe_error)


try:
    checked(SPEC['producer'])
    parent=json.loads(checked(SPEC['parent']).read_text());checked(parent['producer'])
    check(parent['status']=='measured' and parent['column_steps']==7,'seven complete pilots')
    primary=json.loads(checked(parent['specification']).read_text())
    previous=json.loads(checked(primary['parent']).read_text())
    previous_spec=json.loads(checked(previous['specification']).read_text())
    native=json.loads(checked(previous_spec['native_parent']).read_text())
    settings=native['levels'][0]['settings']
    constants={};eos=checked(SPEC['eos'])
    for node in ast.parse(eos.read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),str(eos),'eval'),{},constants)
    solver=dict(np=np,LD=LD);functions(SPEC['solver'],{'matrix','solve'},solver)
    with np.load(checked(parent['pilot_trajectory']),allow_pickle=False) as data:
        states=data['states'];auxiliary=data['auxiliary'];geometry=tuple(data[n] for n in ('h','d','z','limit','area_sum'))
    h,d,z,limit,area=geometry
    old=json.loads(checked(primary['local_defect']).read_text())
    continuous=dict(np=np,h=h,d=d,settings=settings,g=settings['grav'],bt=constants['betaT'],bs=constants['betaS'])
    functions(old['producer'],{'constitutive','physical','rhs'},continuous)
    width=d.copy();width[-1]/=2;weights=settings['rho_0']*area*width
    for index,pilot in enumerate(parent['pilot']):
        before,after=states[index];dt=pilot['dt_seconds']
        physical=audit(before,after,auxiliary[index],dt,geometry,settings,constants,solver,primary['unchanged_criteria']['PE_work_absolute_recovery_J'])
        row=dict(**pilot,physical=physical)
        if pilot['label']=='sheared':
            y0=np.r_[before[:5].ravel(),np.zeros(12)]
            sol=solve_ivp(continuous['rhs'],(0,dt),y0,method='DOP853',rtol=2.5e-13,atol=np.r_[np.full(16,1e-14),np.full(16,1e-22)])
            check(sol.success,'verified continuous pilot reference')
            error=float(np.linalg.norm((after[4]-sol.y[16:20,-1])*weights))
            ratio=error/old['cases'][index]['local_bank_defect_norm_J']
            check(ratio<=.5,'local midpoint defect reduced by at least twofold')
            row.update(local_bank_defect_norm_J=error,fraction_of_previous_local_bank_defect=ratio)
        else:
            check(np.all(after[2:4]==0) and np.all(auxiliary[index,4]==0),'zero-source control')
        result['cases'].append(row)
    guard=json.loads(checked(SPEC['parent_guard']).read_text())
    check('status' not in guard and 'stop_reason' not in guard,'clean pilot guard')
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
                  decision='Midpoint column mechanics, exact-source energy moments and zero-source limit verify. All six local bank defects improve at least twofold. Admit separately specified full-hour column comparison at original levels; no native binding or derivatives yet.')
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','checks','seconds','error')}),flush=True)
