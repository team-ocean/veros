"""Independent decimal observation differences at saved physical/coefficient pairs."""
from pathlib import Path
from decimal import Decimal as D,getcontext
import ast
import copy
import hashlib
import json
import time
import traceback
import numpy as np

B=Path(__file__).resolve().parent
SP=B/'native-background-compensated-observers-saved-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-background-compensated-observers-saved-v1.json'
assert not OUT.exists()
getcontext().prec=90
ZERO=D(0);ONE=D(1);TWO=D(2)
START=time.perf_counter()
result=dict(status='running',stage='source',checks=0,new_native_steps=0,AD_calls=0,reference_roots=0,conditional_moment_pairs=0,cases=[])


def ref(p):
    p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:
        return {n:z[n] for n in z.files}


def exact(v):
    numerator,denominator=v.as_integer_ratio()
    return D(numerator)/D(denominator)


def dec(v):
    return D.from_float(float(v))


def check(okay,name):
    result['checks']+=1;assert bool(okay),name


def save():
    result['seconds']=time.perf_counter()-START
    OUT.write_text(json.dumps(result,indent=2)+'\n')


def norm(v):
    return sum((x*x for x in v),ZERO).sqrt()


def conditional(anchor,row):
    incoming={n:[b+dec(d) for b,d in zip(anchor['old'][n],row['incoming'][n],strict=True)] for n in anchor['old']}
    endpoint={n:[b+dec(d) for b,d in zip(anchor['end'][n],row['delta'][n],strict=True)] for n in anchor['end']}
    kappa=[b+dec(d) for b,d in zip(anchor['kappa'],row['delta_kappa'],strict=True)]
    fraction=anchor['fraction']*(ONE+dec(row['relative_fraction_change']))
    oracle['scope']['dt']=anchor['step']
    value=oracle['frozen'](incoming,endpoint,kappa,fraction,anchor['step'])
    result['conditional_moment_pairs']+=1
    return incoming,endpoint,kappa,fraction,value


def observer(a,b,anchor,row,normal,settings):
    incoming,endpoint,kappa,fraction,value=conditional(anchor,row)
    base=anchor['base'];step=anchor['step'];scope=oracle['scope']
    r=(slice(2,4),slice(2,4));zero4=[ZERO]*4
    df=fraction-anchor['fraction'];dk=[p-b for p,b in zip(kappa,anchor['kappa'],strict=True)]
    dbg=[scope['background']*df if i<3 else ZERO for i in range(4)]
    dtotal=[a+b for a,b in zip(dk,dbg,strict=True)]
    delta={n:[p-b for p,b in zip(endpoint[n],anchor['end'][n],strict=True)] for n in endpoint}
    heat=[step*(value['gamma'][i]*value['mean'][i]-base['gamma'][i]*base['mean'][i]) for i in range(4)]
    source=[step*(p-b) for p,b in zip(value['production'],base['production'],strict=True)]
    physical_work=[p-b for p,b in zip(value['work'],base['work'],strict=True)]
    features=[];alloc_terms=[[] for _ in range(8)]
    total_work=[];bg_work=[];imports=[]
    for ix in range(2,4):
        for iy in range(2,4):
            total_base=[dec(v) for v in b['kappaH'][ix,iy]]
            bg_base=[dec(v) for v in b['research_background_kappa'][ix,iy]]
            total_work.append([step*((total_base[i]+dtotal[i])*value['mid'][i]-total_base[i]*base['mid'][i]) if i<3 else ZERO for i in range(4)])
            bg_work.append([step*((bg_base[i]+dbg[i])*value['mid'][i]-bg_base[i]*base['mid'][i]) if i<3 else ZERO for i in range(4)])
            observed_base=[dec(b['tke_diss'][ix,iy,i])/base['gamma'][i] for i in range(4)]
            observed_plus=[(dec(b['tke_diss'][ix,iy,i])+heat[i]/step)/value['gamma'][i] for i in range(4)]
            qb=oracle['transport'](anchor['kappa']);qp=oracle['transport'](kappa)
            imports.append([step*(p-b) for p,b in zip(scope['mv'](qp,observed_plus),scope['mv'](qb,observed_base),strict=True)])
    repeated=lambda values:[v for _ in range(4) for v in values]
    energy=[dec(v) for v in normal['energy'].ravel()]
    coefficient=[dec(v) for v in normal['coefficient'][...,:3].ravel()]
    bank_ref=dec(normal['background'])
    groups=[repeated(delta['temp']),repeated(delta['salt']),[v/D('1e-6') for v in repeated(delta['energy'])],
        [v/c for v,c in zip(repeated(dtotal[:3]),coefficient,strict=True)],repeated(delta['u']),repeated(delta['v']),
        [v/e for v,e in zip(repeated(source),energy,strict=True)],
        [v/e for v,e in zip([v for row in total_work for v in row],energy,strict=True)],
        [v/e for v,e in zip(repeated(heat),energy,strict=True)],
        [v/e for v,e in zip([v for row in imports for v in row],energy,strict=True)],
        [v/bank_ref for v in repeated(delta['bank'])],[v/scope['background'] for v in repeated(dbg[:3])],
        [v/bank_ref for row in bg_work for v in row],[df]*4,[ZERO]*4]
    features=[v for group in groups for v in group]
    rho=dec(settings['rho_0']);g=dec(settings['grav']);allocation=[ZERO]*8
    for cell,(ix,iy) in enumerate(( (ix,iy) for ix in range(2,4) for iy in range(2,4))):
        area=dec(a['area_t'][ix,iy])
        for i in range(4):
            w=area*scope['width'][i];volume=area*scope['h'][i]
            allocation[0]+=rho*g*(-scope['bt']*delta['temp'][i]+scope['bs']*delta['salt'][i])*volume*dec(a['zt'][i])
            allocation[1]+=rho*source[i]*w;allocation[2]+=rho*heat[i]*w
            allocation[3]+=rho*delta['energy'][i]*w
            if i==1:allocation[4]+=rho*imports[cell][i]*w
            allocation[5]+=rho*physical_work[i]*w;allocation[6]+=rho*bg_work[cell][i]*w
            allocation[7]+=rho*delta['bank'][i]*w
    return features,allocation


def run():
    global oracle
    checked(SPEC['producer'])
    parent=json.loads(checked(SPEC['parent']).read_text());pspec=json.loads(checked(parent['specification']).read_text())
    proof=json.loads(checked(pspec['history_verification']).read_text())
    check(parent['status']=='measured' and len(parent['cases'])==24 and parent['inactive_state_checks']==296,'complete original observer batch and exact inactive carry proof')
    check(proof['compensated_full_physical_response_admitted'],'independent full-root proof reused')
    check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean observer guard')
    source=checked(proof['producer']);functions=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef)]
    setup=copy.deepcopy(next(n for n in functions if n.name=='run'))
    cut=next(i for i,n in enumerate(setup.body) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='trial')
    setup.name='prepare';setup.body=setup.body[:cut]
    setup.body.append(ast.parse('return anchors, raw, base, states, reference').body[0])
    audit_spec=json.loads(checked(proof['specification']).read_text())
    oracle=dict(np=np,D=D,ZERO=ZERO,ONE=ONE,TWO=TWO,Path=Path,ast=ast,json=json,hashlib=hashlib,SPEC=audit_spec,result=dict(checks=0))
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions+[setup],type_ignores=[])),str(source),'exec'),oracle)
    anchors,raw,base,states,reference=oracle['prepare']()
    history=json.loads(checked(pspec['history']).read_text());normal=read(raw['normalization']);settings=raw['settings']
    primary=json.loads(checked(raw['specification']).read_text());native_proof=json.loads(checked(pspec['native_verification']).read_text())
    cases={};worst_ratio=ZERO;worst_relative=ZERO
    for case in parent['cases']:
        result['stage']=case['family']+'-'+str(case['direction'])+'-'+str(case['epsilon'])+'-'+str(case['sign'])
        data=read(case['data']);fs=[];alloc=[];groups_errors=[]
        if case['direction']==2:
            trajectory=next(t for t in history['trajectories'] if t['family']==case['family'] and t['epsilon']==case['epsilon'] and t['sign']==case['sign'])
            initial=trajectory['initial'];rows=trajectory['steps']
        else:
            initial={n:[0.]*4 for n in anchors[0]['old']}
            initial['bank']=data['initial_bank_delta']
            rows=[dict(delta=initial,delta_kappa=[0.]*4,relative_fraction_change=0.) for _ in range(37)]
        for i,anchor in enumerate(anchors):
            row=dict(rows[i]);row['incoming']=initial if i==0 else rows[i-1]['delta']
            if case['direction']!=2:
                # Preserve the exact longdouble affine input, without narrowing it.
                # Physical fields are zero, so no conditional moments need repeating.
                feature=[ZERO]*208
                for cell in range(4):
                    for j in range(4):feature[156+cell*4+j]=exact(data['initial_bank_delta'][j])/dec(normal['background'])
                allocation=[ZERO]*8
                allocation[7]=sum((dec(settings['rho_0'])*dec(base['area_t'][ix,iy])*oracle['scope']['width'][j]*exact(data['initial_bank_delta'][j]) for ix in range(2,4) for iy in range(2,4) for j in range(4)),ZERO)
            else:
                feature,allocation=observer(base if i==0 else states[i-1],states[i],anchor,row,normal,settings)
            fs.append(feature);alloc.append(allocation)
            for name,lo,hi in primary['feature_groups']:
                error=norm([exact(n)-r for n,r in zip(data['features'][i,lo:hi],feature[lo:hi],strict=True)])
                scale=norm(feature[lo:hi]);bound=D('2e-12')*scale+D('1e-65')
                check(error<=bound,'independent conditional observer '+name)
                ratio=error/bound;worst_ratio=max(worst_ratio,ratio)
                if scale>D('1e-65'):worst_relative=max(worst_relative,error/scale)
        allocation=[alloc[-1][i] if i in (0,3,7) else sum((r[i] for r in alloc),ZERO) for i in range(8)]
        errors=[abs(exact(n)-r) for n,r in zip(data['allocations'],allocation,strict=True)]
        check(all(e<=D('2e-12')*abs(v)+D('1e-65') for e,v in zip(errors,allocation,strict=True)),'independent cumulative allocations')
        key=(case['family'],case['direction'],case['epsilon'],case['sign']);cases[key]=(fs[-1],allocation)
        result['cases'].append(dict(family=case['family'],direction=case['direction'],epsilon=case['epsilon'],sign=case['sign'],maximum_allocation_error_J=float(max(errors))))
    initial_energy=sum((dec(settings['rho_0'])*dec(base['area_t'][ix,iy])*oracle['scope']['width'][j]*dec(base['tke'][ix,iy,j,int(base['tau'])]) for ix in range(2,4) for iy in range(2,4) for j in range(4)),ZERO)
    entries=[]
    for family in ('ideal','actual_input'):
        for index in range(3):
            derivative=[dec(v) for v in read(raw['streamed_products'][index]['steps'][-1]['features'])['tangent']]
            aj=[dec(row[index]) for row in native_proof['cumulative_allocation_Jacobian_per_initial_physical_bank']]
            for epsilon in (.001,.0003):
                plus,minus=cases[(family,index,epsilon,1)],cases[(family,index,epsilon,-1)]
                fd=[(p-m)/(TWO*D(str(epsilon))) for p,m in zip(plus[0],minus[0],strict=True)]
                errors=[]
                for name,lo,hi in primary['feature_groups']:
                    error=norm([p-d for p,d in zip(fd[lo:hi],derivative[lo:hi],strict=True)])
                    bound=D('1e-8')+D('.002')*norm(derivative[lo:hi]);check(error<=bound,'independent original featureFD '+name);errors.append(float(error/bound))
                afd=[(p-m)/(TWO*D(str(epsilon))*initial_energy) for p,m in zip(plus[1],minus[1],strict=True)]
                check(all(abs(p-d)<=D('1e-8')+D('.002')*abs(d) for p,d in zip(afd,aj,strict=True)),'independent original allocationFD')
                entries.append(dict(family=family,direction=index,epsilon=epsilon,group_error_to_tolerance=errors))
    gradient=dec(native_proof['cumulative_allocation_Jacobian_per_initial_physical_bank'][5][2])*initial_energy
    orders=[]
    for family in ('ideal','actual_input'):
        for sign in (-1,1):
            rem=[abs(cases[(family,2,eps,sign)][1][5]-D(str(eps))*D(sign)*gradient) for eps in (.001,.0003)]
            order=(rem[1]/rem[0]).ln()/(D('.0003')/D('.001')).ln()
            check(order>=D('1.8'),'original observer-allocation Taylor gate')
            orders.append(dict(family=family,sign=sign,order=float(order)))
    change=cases[('actual_input',2,.001,1)][1][5];prediction=D('.001')*gradient
    prediction_error=abs(change-prediction)/abs(prediction);check(prediction_error<=D('.1'),'original useful-point prediction')
    check(result['conditional_moment_pairs']==296,'only296conditional moment pairs and no root replay')
    result.update(status='verified',stage='complete',full_compensated_observers_admitted=True,candidate_segmented_reverse_admitted=True,
        maximum_observer_relative_error=float(worst_relative),maximum_observer_error_to_verification_bound=float(worst_ratio),
        feature_group_checks_per_family=90,cumulative_allocation_checks_per_family=48,FD=entries,Taylor_orders=orders,
        positive_prediction_error_fraction=float(prediction_error),independent_precision=90,
        scope='208original observations/eight allocations at90digits conditional on saved physical/coefficient responses, backed by independent full-root proof. All3funds and original FD/Taylor/prediction criteria. Distinct revised residual-preserving response; original ordinary-native failure retained.',
        original_ordinary_native_Taylor_gate_cleared=False,
        decision='Admit a separately scoped native37step complete checkpoint/transpose test with the verified compensated finite-response evaluation. No time/range/physics/scheme adoption.')


try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent']);save()
print(json.dumps({n:result.get(n) for n in ('status','stage','full_compensated_observers_admitted','maximum_observer_relative_error','conditional_moment_pairs','Taylor_orders','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
