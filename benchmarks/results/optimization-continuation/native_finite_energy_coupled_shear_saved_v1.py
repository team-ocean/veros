"""Independent momentum, source and coupled-energy reconstruction from saved fields."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

ROOT=Path(__file__).resolve().parent
SP=ROOT/'native-finite-energy-coupled-shear-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=ROOT/'native-finite-energy-coupled-shear-saved-v1.json'
assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,cases=[],new_model_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:return {n:data[n] for n in data.files}


def check(condition,name):
    result['checks']+=1;assert bool(condition),name


def functions(item,names,scope):
    p=checked(item);nodes=[n for n in ast.walk(ast.parse(p.read_text())) if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen independent oracles')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),scope)


def audit(a,b,settings,credited,source_oracle,solver,pe_bound,constants):
    t0,t1=int(a['tau']),int(b['tau']);dt=LD(settings['dt_tracer']);rho=LD(settings['rho_0']);g=LD(settings['grav'])
    bt,bs,re,theta,s0=(LD(constants[n]) for n in ('betaT','betaS','rho0','theta0','S0'))
    h,d=a['dzt'].astype(LD),a['dzw'].astype(LD)
    area=a['area_t'][2:4,2:4,None].astype(LD);volume=area*h*a['maskT'][2:4,2:4]
    width=d.copy();width[-1]/=2;wv=area*width*a['maskW'][2:4,2:4]
    old=a['tke'][2:4,2:4,:,t0].astype(LD);new=b['tke'][2:4,2:4,:,t1].astype(LD)
    source=source_oracle(b)[2:4,2:4]
    check(np.allclose(source,credited[2:4,2:4],rtol=1e-12,atol=1e-18),'native new-gradient source interpolation')
    available=old+dt*source
    check(np.min(old)>0 and np.min(source)>=0 and np.min(new)>=0 and not np.any(b['tke_surf_corr']),'positive physical banks/source')
    k=b['kappaH'][2:4,2:4].astype(LD);nominal=(b['kappaM'][2:4,2:4]/b['Prandtlnumber'][2:4,2:4]).astype(LD)
    max_equation_error=LD(0)
    for x in range(2,4):
        for y in range(2,4):
            for name in ('temp','salt','u','v'):
                if name in ('temp','salt'):coefficient=b['kappaH'][x,y].astype(LD)
                else:
                    neighbor=b['kappaM'][x+1,y] if name=='u' else b['kappaM'][x,y+1]
                    coefficient=(b['kappaM'][x,y].astype(LD)+neighbor.astype(LD))/2
                matrix=solver['matrix'](coefficient,h,d,dt)
                before=a[name][x,y,:,t0].astype(LD);after=b[name][x,y,:,t1].astype(LD)
                check(np.allclose(after,solver['solve'](matrix,before),rtol=1e-12,atol=1e-11),'independent native column '+name)
                max_equation_error=max(max_equation_error,np.max(abs(matrix@after-before)))
    T,S=(b[n][2:4,2:4,:,t1].astype(LD) for n in ('temp','salt'))
    N=g*re/rho*(bt*np.diff(T,axis=-1)-bs*np.diff(S,axis=-1))/d[:-1]
    check(np.all(N>=0) and np.allclose(N,b['Nsqr'][2:4,2:4,:-1,t1],rtol=1e-11,atol=1e-14),'stable updated buoyancy')
    E=a['tke'][2:4,2:4,:,t0].astype(LD);square=np.sqrt(E)
    length=np.sqrt(2)*square/np.sqrt(np.maximum(LD('1e-12'),a['Nsqr'][2:4,2:4,:,t0].astype(LD)))
    length=np.maximum(LD(settings['mxl_min']),np.minimum(np.minimum(length,-a['zw'].astype(LD)+d/2),a['ht'][2:4,2:4,None].astype(LD)+a['zw'].astype(LD)))
    check(np.allclose(length,b['mxl'][2:4,2:4],rtol=1e-12,atol=0),'incoming energy mixing length')
    check(np.allclose(np.minimum(LD(settings['kappaM_max']),LD(settings['c_k'])*length*square),b['kappaM'][2:4,2:4],rtol=1e-12,atol=0),'incoming nominal viscosity')
    gamma=LD(settings['c_eps'])*square/length
    q=dt*gamma;q[...,:-1]+=dt*nominal[...,:-1]*N/available[...,:-1]
    phi=-np.expm1(-q)/q;factor=k[...,:-1]/nominal[...,:-1]
    root=float(np.max(abs(factor-phi[...,:-1])))
    check(root<=1e-10 and np.all((factor>0)&(factor<1)),'coupled source-funded root')
    check(np.allclose(new,available*np.exp(-q),rtol=1e-11,atol=0),'source-funded exponential bank')
    work=np.zeros_like(E);work[...,:-1]=dt*k[...,:-1]*N
    heat=dt*b['tke_diss'][2:4,2:4].astype(LD)
    check(np.allclose(heat,dt*gamma*available*phi,rtol=1e-11,atol=0),'source-funded dissipation')
    bank_error=float(np.max(abs(available-new-work-heat))/np.max(abs(available)))
    check(bank_error<=500*np.finfo(float).eps and np.min(work)>=0 and np.min(heat)>=0,'per-W energy budget')
    dT=T-a['temp'][2:4,2:4,:,t0].astype(LD);dS=S-a['salt'][2:4,2:4,:,t0].astype(LD)
    pe=g*re*np.sum((-bt*dT+bs*dS)*volume*a['zt'].astype(LD),dtype=LD)
    pe0=g*re*np.sum((-bt*(a['temp'][2:4,2:4,:,t0].astype(LD)-theta)+bs*(a['salt'][2:4,2:4,:,t0].astype(LD)-s0))*volume*a['zt'].astype(LD),dtype=LD)
    work_j=rho*np.sum(work*wv,dtype=LD);heat_j=rho*np.sum(heat*wv,dtype=LD);shear_j=rho*dt*np.sum(source*wv,dtype=LD)
    ke0=ke1=dk=be=LD(0)
    for name,grid in (('u','U'),('v','V')):
        before=a[name][2:4,2:4,:,t0].astype(LD);after=b[name][2:4,2:4,:,t1].astype(LD)
        vv=a['area_'+name][2:4,2:4,None].astype(LD)*h*a['mask'+grid][2:4,2:4]
        ke0+=rho/2*np.sum(before*before*vv,dtype=LD);ke1+=rho/2*np.sum(after*after*vv,dtype=LD)
        dk+=rho/2*np.sum((after-before)*(after+before)*vv,dtype=LD);be+=rho/2*np.sum((after-before)**2*vv,dtype=LD)
    e0=rho*np.sum(old*wv,dtype=LD);e1=rho*np.sum(new*wv,dtype=LD);de=rho*np.sum((new-old)*wv,dtype=LD)
    bound=LD(500)*LD(np.finfo(float).eps)*(abs(ke0)+abs(ke1)+abs(pe0)+abs(pe0+pe)+abs(e0)+abs(e1)+abs(shear_j)+abs(work_j)+abs(be)+abs(heat_j)+1)
    balance=dk+pe+de+be+heat_j
    check(abs(pe-work_j)<=pe_bound,'original absolute PE-work recovery')
    check(abs(balance)<=bound and abs(dk+shear_j+be)<=bound,'complete physical energy and momentum recovery')
    historical=rho*dt*np.sum(b['K_diss_v'][2:4,2:4].astype(LD)*wv,dtype=LD)
    check(abs(historical-shear_j-2*be)<=bound,'historical diagnostic contains twice BE damping')
    for name,change in (('temp',dT),('salt',dS)):
        inv=np.sum(a[name][2:4,2:4,:,t0].astype(LD)*volume,dtype=LD)
        check(abs(np.sum(change*volume,dtype=LD))<=LD('1e-12')*max(abs(inv),1),'conserved inventory '+name)
    adv=max(float(np.max(abs(b[name][2:4,2:4,:,t0]))*dt) for name in ('dtemp','dsalt'))
    check(adv<=1e-11,'homogeneous tracer advection')
    cfl=float(np.max(abs(b['u'][2:4,2:4,:,t1]))*dt/LD(a['dxt'][2]));check(cfl<=.5,'momentum CFL')
    return dict(initial_bank_J=float(e0),remaining_bank_J=float(e1),physical_shear_J=float(shear_j),BE_heat_J=float(be),
                TKE_heat_J=float(heat_j),mixing_work_J=float(work_j),PE_gain_J=float(pe),KE_change_J=float(dk),energy_residual_J=float(balance),
                recovery_bound_J=float(bound),PE_work_error_J=float(abs(pe-work_j)),root_maximum_error=root,bank_relative_error=bank_error,
                historical_credit_excess_J=float(historical-shear_j),negative_oracle_bound_ratio=float((historical-shear_j)/bound),
                source_initial_bank_fraction=float(shear_j/e0),momentum_CFL=cfl,maximum_native_equation_residual=float(max_equation_error))


try:
    parent=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text())
    check(parent['status']=='measured' and parent['native_steps']==2 and parent['AD_calls']==0,'two completed native steps')
    checked(parent['producer']);checked(primary['policy']);checked(primary['shear_source_lineage'])
    for item in primary['native_sources']:checked(item)
    reference=json.loads(checked(primary['reference']).read_text());ref_initial=read(reference['initial']);ref_endpoint=read(reference['endpoint'])
    solver_proof=json.loads(checked(primary['solver_verification']).read_text());solver=dict(np=np,LD=LD)
    functions(solver_proof['producer'],{'matrix','solve'},solver)
    source_scope=dict(np=np,LD=LD);functions(solver_proof['producer'],{'shear_source'},source_scope)
    constants={};eos=next(i for i in primary['native_sources'] if i['path'].endswith('/density/linear_eq.py'))
    for node in ast.parse(checked(eos).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),eos['path'],'eval'),{},constants)
    zero=None
    for case in parent['cases']:
        a,b=read(case['initial']),read(case['endpoint']);credit=read(case['credited_source'])['rate']
        check(a.keys()==b.keys()==ref_initial.keys() and len(a)==145,'all145finite native fields')
        check(all(np.isfinite(v).all() for v in b.values()),'finite full carry')
        check(float(b['time']-a['time'])==14.0625 and int(b['itt'])==1 and int(b['carry_failure_code'])==0,'native clocks/status')
        check(all(np.array_equal(a[n],ref_initial[n]) for n in a if n!='u'),'initial fields fixed except declared shear')
        if case['label']=='zero_shear':
            check(all(np.array_equal(a[n],ref_initial[n]) and np.array_equal(b[n],ref_endpoint[n]) for n in a),'bitwise zero-source control')
            zero=b
        else:
            h=a['dzt'].astype(LD);center=np.sum(a['zt'].astype(LD)*h)/np.sum(h)
            expected=LD(primary['shear_amplitude'])*(a['zt'].astype(LD)-center)/100
            check(np.allclose(a['u'],expected[None,None,:,None]*a['maskU'][...,None],rtol=1e-14,atol=1e-14),'declared shear profile')
            check(all(np.array_equal(b[n],zero[n]) for n in ('kappaM','mxl','sqrttke','Prandtlnumber')),'fixed incoming coefficients for prediction')
        summary=audit(a,b,case['settings'],credit,source_scope['shear_source'],solver,LD(primary['PE_recovery_bound_J']),constants)
        if case['label']=='predicted_shear':
            check(np.isclose(summary['source_initial_bank_fraction'],.1,rtol=1e-10,atol=1e-12),'predicted10percent bank production')
            check(summary['negative_oracle_bound_ratio']>100,'double-credit error independently detectable')
        result['cases'].append(dict(label=case['label'],summary=summary,initial=case['initial'],endpoint=case['endpoint']))
    check(len(result['cases'])==2,'both declared cases independently reconstructed')
    guard=json.loads(checked(SPEC['parent_guard']).read_text());check('status' not in guard and 'stop_reason' not in guard,'clean resource guard')
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
                  decision='Native momentum/source prediction and conservative shear-funded coupled bank pass the original one-step energy/root criteria. Zero-source replay passes. Using historical Kdissv as production would overfund the bank by2BEheat, far above recovery uncertainty. Temporal accuracy, derivatives, other work sources and production adoption remain open.')
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','checks','seconds','error')}),flush=True)
