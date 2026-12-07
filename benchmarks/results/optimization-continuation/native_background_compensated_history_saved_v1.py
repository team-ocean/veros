"""Independent ninety-digit absolute replay of the native-residual response map."""
from pathlib import Path
from decimal import Decimal as D,getcontext
import ast
import hashlib
import json
import time
import traceback
import numpy as np

B=Path(__file__).resolve().parent
SP=B/'native-background-compensated-history-saved-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-background-compensated-history-saved-v1.json'
assert not OUT.exists()
START=time.perf_counter();getcontext().prec=90
ZERO=D(0);ONE=D(1);TWO=D(2)
result=dict(status='running',stage='source',checks=0,reference_roots=0,reference_evaluations=0,new_native_steps=0,AD_calls=0,trajectories=[])


def ref(p):
    p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:
        return {n:z[n] for n in z.files}


def dec(v):
    return D.from_float(float(v))


def check(okay,name):
    result['checks']+=1;assert bool(okay),name


def save():
    result['seconds']=time.perf_counter()-START
    OUT.write_text(json.dumps(result,indent=2)+'\n')


def physical_state(a):
    tau=int(a['tau'])
    value={n:[dec(v) for v in a[s][2,2,:,tau]] for n,s in [('temp','temp'),('salt','salt'),('u','u'),('v','v'),('energy','tke'),('Nsqr','Nsqr')]}
    value['bank']=[dec(v) for v in a['research_background_energy'][2,2]]
    return value


def matrix(kappa,step):
    a=scope['identity']()
    for i in range(3):
        c=step*kappa[i]/(TWO*scope['d'][i])
        a[i][i]+=c/scope['h'][i];a[i][i+1]-=c/scope['h'][i]
        a[i+1][i+1]+=c/scope['h'][i+1];a[i+1][i]-=c/scope['h'][i+1]
    return a


def transport(kappa):
    q=[[ZERO]*4 for _ in range(4)]
    for i in range(3):
        c=scope['alpha']*(kappa[i]+kappa[i+1])/(TWO*scope['h'][i+1])
        q[i][i]-=c/scope['width'][i];q[i][i+1]+=c/scope['width'][i]
        q[i+1][i]+=c/scope['width'][i+1];q[i+1][i+1]-=c/scope['width'][i+1]
    return q


def frozen(incoming,endpoint,kappa,fraction,step):
    mid=[(a+b)/TWO for a,b in zip(incoming['Nsqr'],endpoint['Nsqr'],strict=True)]
    rate=[scope['ck']*(TWO/n).sqrt() for n in mid]
    gamma=[scope['ce']*(n/TWO).sqrt() for n in mid]
    um=[(a+b)/TWO for a,b in zip(incoming['u'],endpoint['u'],strict=True)]
    vm=[(a+b)/TWO for a,b in zip(incoming['v'],endpoint['v'],strict=True)]
    production=[kappa[i]*(((um[i+1]-um[i])/scope['d'][i])**2+((vm[i+1]-vm[i])/scope['d'][i])**2) for i in range(3)]+[ZERO]
    q=transport(kappa)
    loss=[gamma[i]+(rate[i]*mid[i] if i<3 else ZERO) for i in range(4)]
    m=[[q[i][j]-(loss[i] if i==j else ZERO) for j in range(4)] for i in range(4)]
    end,mean,_=scope['moments'](incoming['energy'],production,m)
    work=[step*kappa[i]*mid[i] if i<3 else ZERO for i in range(4)]
    bgwork=[step*scope['background']*fraction*mid[i] if i<3 else ZERO for i in range(4)]
    return dict(mid=mid,rate=rate,gamma=gamma,production=production,q=q,energy=end,mean=mean,work=work,bgwork=bgwork,
        physical_work_J=scope['mass']*scope['dot'](work,scope['width']))


def make_anchor(a,b,step):
    incoming,endpoint=physical_state(a),physical_state(b)
    kappa=[dec(v) for v in b['kappaM'][2,2]];fraction=dec(b['research_background_factor'][2,2])
    branch='ample' if fraction==ONE else ('empty' if fraction==ZERO else 'limited')
    scope['dt']=step
    base=frozen(incoming,endpoint,kappa,fraction,step)
    cn_defects={}
    for name in ('temp','salt','u','v'):
        total=[kappa[i]+(scope['background']*fraction if name in ('temp','salt') and i<3 else ZERO) for i in range(4)]
        m=matrix(total,step);old=list(incoming[name]);end=list(endpoint[name])
        if name=='salt':
            reference=old[0];old=[v-reference for v in old];end=[v-reference for v in end]
        rhs=[TWO*o-v for o,v in zip(old,scope['mv'](m,old),strict=True)]
        if name=='temp':rhs[-1]+=step*scope['flux']/scope['h'][-1]
        cn_defects[name]=[v-r for v,r in zip(scope['mv'](m,end),rhs,strict=True)]
    eos=[scope['g']*(scope['bt']*(endpoint['temp'][i+1]-endpoint['temp'][i])-scope['bs']*(endpoint['salt'][i+1]-endpoint['salt'][i]))/scope['d'][i] for i in range(3)]
    eos.append(eos[-1])
    return dict(old=incoming,end=endpoint,kappa=kappa,fraction=fraction,branch=branch,step=step,base=base,
        cn_defects=cn_defects,eos_defect=[a-b for a,b in zip(endpoint['Nsqr'],eos,strict=True)],
        energy_defect=[a-b for a,b in zip(endpoint['energy'],base['energy'],strict=True)],
        root_defect=[kappa[i]-base['rate'][i]*base['mean'][i] for i in range(4)],
        bank_defect=[endpoint['bank'][i]-incoming['bank'][i]+base['bgwork'][i] for i in range(4)])


def evaluate(x,incoming,anchor):
    result['reference_evaluations']+=1
    check(result['reference_evaluations']<=SPEC['budget']['maximum_reference_evaluations'],'independent evaluation cap')
    step=anchor['step'];scope['dt']=step
    kappa=x[:4];fraction=x[4] if anchor['branch']=='limited' else anchor['fraction']
    endpoint={}
    for name in ('temp','salt','u','v'):
        total=[kappa[i]+(scope['background']*fraction if name in ('temp','salt') and i<3 else ZERO) for i in range(4)]
        old=list(incoming[name]);reference=old[0] if name=='salt' else ZERO
        old=[v-reference for v in old]
        ordinary=scope['cn'](old,total,scope['flux'] if name=='temp' else ZERO)
        correction=scope['solve'](matrix(total,step),anchor['cn_defects'][name])
        endpoint[name]=[o+c+reference for o,c in zip(ordinary,correction,strict=True)]
    n=[scope['g']*(scope['bt']*(endpoint['temp'][i+1]-endpoint['temp'][i])-scope['bs']*(endpoint['salt'][i+1]-endpoint['salt'][i]))/scope['d'][i] for i in range(3)]
    n.append(n[-1]);endpoint['Nsqr']=[a+b for a,b in zip(n,anchor['eos_defect'],strict=True)]
    value=frozen(incoming,endpoint,kappa,fraction,step)
    endpoint['energy']=[a+b for a,b in zip(value['energy'],anchor['energy_defect'],strict=True)]
    endpoint['bank']=[incoming['bank'][i]-value['bgwork'][i]+anchor['bank_defect'][i] for i in range(4)]
    residual=[(kappa[i]-value['rate'][i]*value['mean'][i]-anchor['root_defect'][i])/anchor['kappa'][i] for i in range(4)]
    if anchor['branch']=='limited':
        funding=(value['bgwork'][2]-anchor['base']['bgwork'][2]-(incoming['bank'][2]-anchor['old']['bank'][2]))/anchor['base']['bgwork'][2]
        residual.append(funding)
    return residual,endpoint,value


def root(incoming,anchor):
    result['reference_roots']+=1
    check(result['reference_roots']<=SPEC['budget']['maximum_reference_roots'],'independent root cap')
    x=list(anchor['kappa'])+([anchor['fraction']] if anchor['branch']=='limited' else [])
    for iteration in range(8):
        residual,endpoint,value=evaluate(x,incoming,anchor);error=max(abs(v) for v in residual)
        if error<D('1e-60'):break
        n=len(x);jac=[[ZERO]*n for _ in range(n)]
        for j in range(n):
            step=abs(x[j])*D('1e-28');xp,xm=list(x),list(x);xp[j]+=step;xm[j]-=step
            rp,_,_=evaluate(xp,incoming,anchor);rm,_,_=evaluate(xm,incoming,anchor)
            for i in range(n):jac[i][j]=(rp[i]-rm[i])/(TWO*step)
        update=scope['solve'](jac,[-r for r in residual]);x=[a+b for a,b in zip(x,update,strict=True)]
    else:raise AssertionError('independent absolute root convergence')
    check(min(x[:4])>0,'independent physical viscosity positive')
    if len(x)==5:check(ZERO<x[4]<ONE,'independent limited fraction interior')
    correction=ZERO
    if anchor['branch']=='limited':
        correction=endpoint['bank'][2]-anchor['end']['bank'][2]
        check(abs(correction)<abs(anchor['base']['bgwork'][2])*D('1e-60'),'limiting reserve exact constraint transfer')
        endpoint['bank'][2]=anchor['end']['bank'][2]
    check(min(endpoint['bank'])>=0 and min(endpoint['energy'])>=0,'independent nonnegative finite funds/physical energy')
    for name in ('temp','salt'):
        inventory=sum(((endpoint[name][i]-anchor['end'][name][i]-incoming[name][i]+anchor['old'][name][i])*scope['h'][i] for i in range(4)),ZERO)
        check(abs(inventory)<D('1e-75'),'independent finite tracer inventory')
    source=value['production'];imports=[anchor['step']*v for v in scope['mv'](value['q'],value['mean'])]
    balance=[]
    for i in range(4):
        heat=anchor['step']*value['gamma'][i]*value['mean'][i]
        defect=anchor['step']*anchor['root_defect'][i]*value['mid'][i] if i<3 else ZERO
        balance.append(incoming['energy'][i]+anchor['step']*source[i]+imports[i]-endpoint['energy'][i]-value['work'][i]-heat+anchor['energy_defect'][i]+defect)
    check(max(abs(v) for v in balance)<D('1e-65'),'independent exact forced-linear budget with explicit baseline defects')
    check(abs(scope['dot'](imports,scope['width']))<D('1e-75'),'independent transport conservative')
    return x,endpoint,value,error,iteration,correction


def run():
    global scope
    checked(SPEC['producer'])
    parent=json.loads(checked(SPEC['parent']).read_text());pspec=json.loads(checked(parent['specification']).read_text())
    check(parent['status']=='measured' and len(parent['trajectories'])==8,'complete compensated full history')
    check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean producer guard')
    reference=json.loads(checked(pspec['reference']).read_text());rspec=json.loads(checked(reference['specification']).read_text())
    source=checked(reference['producer']);functions=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef)]
    scope=dict(D=D,np=np,ZERO=ZERO,ONE=ONE,TWO=TWO)
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),scope)
    independent=json.loads(checked(SPEC['moment_reference']).read_text());moment_source=checked(independent['producer'])
    function=next(n for n in ast.parse(moment_source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='augmented_moments')
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(moment_source),'exec'),scope)
    scope['scope']=scope;scope['moments']=scope['augmented_moments']
    raw=json.loads(checked(pspec['native_report']).read_text());base=read(raw['baseline']['initial']);states=[read(i) for i in raw['baseline']['states']]
    settings=raw['settings'];fine=raw['prefix_settings'];constants={}
    for node in ast.parse(checked(rspec['eos']).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),'frozenEOS','eval'),{},constants)
    for item in rspec['sources']:checked(item)
    scope.update(h=[dec(v) for v in base['dzt']],d=[dec(v) for v in base['dzw']],
        g=dec(settings['grav']),bt=dec(constants['betaT']),bs=dec(constants['betaS']),ck=dec(settings['c_k']),ce=dec(settings['c_eps']),
        alpha=dec(settings['alpha_tke']),background=dec(2e-5),flux=dec(base['forc_temp_surface'][2,2]),
        mass=dec(settings['rho_0'])*sum((dec(v) for v in base['area_t'][2:4,2:4].ravel()),ZERO))
    scope['width']=scope['d'].copy();scope['width'][-1]/=TWO
    anchors=[make_anchor(base if i==0 else states[i-1],b,dec(fine['dt_mom'] if i<16 else settings['dt_mom'])) for i,b in enumerate(states)]
    check([a['branch'] for a in anchors]==parent['branches'],'same frozen native branch schedule')
    for trial in parent['trajectories']:
        incoming={n:[v+dec(d) for v,d in zip(anchors[0]['old'][n],trial['initial'][n],strict=True)] for n in anchors[0]['old']}
        total=ZERO;rows=[]
        for i,anchor in enumerate(anchors):
            result['stage']=trial['family']+'-'+str(trial['epsilon'])+'-'+str(trial['sign'])+'-step-'+str(i+1)
            x,endpoint,value,error,iterations,correction=root(incoming,anchor)
            delta_work=value['physical_work_J']-anchor['base']['physical_work_J'];total+=delta_work
            saved=trial['steps'][i];check(saved['step']==i+1 and saved['branch']==anchor['branch'],'same step labels')
            fields=[]
            for name in endpoint:
                exact=[a-b for a,b in zip(endpoint[name],anchor['end'][name],strict=True)]
                errors=[abs(dec(n)-r) for n,r in zip(saved['delta'][name],exact,strict=True)]
                scale=max(abs(v) for v in exact)
                relative=max(errors)/scale if scale>D('1e-65') else ZERO
                check(relative<D('2e-12') if scale>D('1e-65') else max(errors)<D('1e-65'),'independent finite field '+name)
                fields.append(dict(field=name,relative_error=float(relative),absolute_error=float(max(errors))))
            step_error=dec(saved['diagnostics']['physical_work_change_J'])-delta_work
            rows.append(dict(step=i+1,branch=anchor['branch'],root_residual_decimal=str(error),iterations=iterations,
                work_response_error_J_decimal=str(step_error),constraint_transfer_decimal=str(correction),fields=fields))
            incoming=endpoint
        response_error=dec(trial['physical_work_change_J'])-total
        curvature=D(next(t['remainder_J_decimal'] for t in reference['reference_trials'] if t['family']==trial['family'] and t['epsilon']==trial['epsilon'] and t['sign']==trial['sign']))
        ratio=abs(response_error)/curvature
        check(ratio<D('.01'),'full response error below1percent resolved original curvature')
        result['trajectories'].append(dict(family=trial['family'],epsilon=trial['epsilon'],sign=trial['sign'],
            reference_work_change_J_decimal=str(total),response_error_J_decimal=str(response_error),
            resolved_curvature_J_decimal=str(curvature),error_to_curvature_ratio=float(ratio),steps=rows))
        save()
    check(result['reference_roots']==296,'all296independent physical steps')
    check(all(t['order']>=1.8 for t in parent['Taylor_orders']),'original full-horizon Taylor orders')
    result.update(status='verified',stage='complete',compensated_full_physical_response_admitted=True,
        maximum_response_error_J=max(abs(float(t['response_error_J_decimal'])) for t in result['trajectories']),
        maximum_error_to_curvature_ratio=max(t['error_to_curvature_ratio'] for t in result['trajectories']),
        Taylor_orders=parent['Taylor_orders'],independent_precision=90,
        scope='Native-baseline residual-preserving physical-column map. Direct90digit augmented series and absolute roots independent of binary64block/increment solver; frozen CN/EOS/root equations shared. All native CN/EOS/moment/root/bank baseline defects retained. No150field/fullfeature/reverse/finite-time/range/adoption promotion.',
        original_native_full37step_Taylor_gate_cleared=False,
        decision='Compensated finite-response representation resolves original-radius full-horizon physical mixing-work curvature through native tiny-bank/depletion/empty history. Advance remaining full-carry/feature and time-effect validation; original ordinary-native failure retained.')


try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'])
    save()
print(json.dumps({n:result.get(n) for n in ('status','stage','compensated_full_physical_response_admitted','maximum_response_error_J','maximum_error_to_curvature_ratio','reference_roots','reference_evaluations','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
