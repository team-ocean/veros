"""Ninety-digit independent audit of fixed-native-baseline increment roots."""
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
SP=B/'native-background-compensated-root-saved-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-background-compensated-root-saved-v1.json'
assert not OUT.exists()
START=time.perf_counter();getcontext().prec=90
result=dict(status='running',checks=0,new_native_steps=0,AD_calls=0,reference_root_solves=0,reference_evaluations=0)


def ref(p):
    p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item
    return Path(item['path'])


def dec(v):
    return D.from_float(float(v))


def check(okay,name):
    result['checks']+=1;assert bool(okay),name


def run():
    checked(SPEC['producer'])
    parent=json.loads(checked(SPEC['parent']).read_text())
    pspec=json.loads(checked(parent['specification']).read_text())
    proof=json.loads(checked(pspec['primitive_verification']).read_text())
    check(parent['status']=='measured' and len(parent['roots'])==8,'all coupled response roots present')
    check(proof['compensated_primitives_admitted'],'primitive proof present')
    check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean root guard')
    source=checked(proof['producer'])
    # Reuse only the independent oracle setup, stopping before its finite-response loop.
    functions=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef)]
    setup=copy.deepcopy(next(n for n in functions if n.name=='run'))
    cut=next(i for i,n in enumerate(setup.body) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='field_map' for t in n.targets))
    setup.name='prepare';setup.body=setup.body[:cut]
    setup.body.append(ast.parse('return scope, bank, x, base, original').body[0])
    audit_spec=json.loads(checked(proof['specification']).read_text())
    harness=dict(np=np,Path=Path,D=D,ast=ast,json=json,hashlib=hashlib,SPEC=audit_spec,result=dict(checks=0))
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions+[setup],type_ignores=[])),str(source),'exec'),harness)
    scope,bank,xb,base,original=harness['prepare']()
    rb,_=scope['evaluate'](xb,bank)
    funding_defect=rb[4]*bank[2]
    check(base['background_remaining'][2]>0,'native positive reserve retained at exact frozen coefficients')
    check(min(base['background_remaining'][:2])>0,'other baseline funds positive')
    rows=[]
    for trial in parent['roots']:
        result['reference_root_solves']+=1
        bp=list(bank);bp[2]+=dec(trial['delta_bank'])
        def evaluate(x):
            result['reference_evaluations']+=1
            check(result['reference_evaluations']<=SPEC['budget']['maximum_reference_evaluations'],'reference cap')
            residual,value=scope['evaluate'](x,bp)
            residual=[residual[i]-rb[i] for i in range(4)]+[residual[4]-funding_defect/bp[2]]
            return residual,value
        x=list(xb)
        for iteration in range(8):
            residual,value=evaluate(x)
            error=max(abs(v) for v in residual)
            if error<D('1e-65'):break
            jac=[[D(0)]*5 for _ in range(5)]
            for j in range(5):
                step=abs(x[j])*D('1e-30')
                xp,xm=list(x),list(x);xp[j]+=step;xm[j]-=step
                rp,_=evaluate(xp);rm,_=evaluate(xm)
                for i in range(5):jac[i][j]=(rp[i]-rm[i])/(D(2)*step)
            update=scope['solve'](jac,[-v for v in residual])
            x=[a+b for a,b in zip(x,update,strict=True)]
        else:raise AssertionError('independent residual-preserving root convergence')
        check(min(x[:4])>0 and D(0)<x[4]<D(1),'independent root same branch')
        check(min(value['background_remaining'][:3])>0,'independent positive native funding reserves')
        check(abs(value['background_remaining'][2]-base['background_remaining'][2])<D('1e-65'),'limiting native reserve unchanged')
        change=value['physical_work_J']-base['physical_work_J']
        work_error=dec(trial['physical_work_change_J'])-change
        reference_trial=next(t for t in original['reference_trials'] if t['family']==trial['family'] and t['epsilon']==trial['epsilon'] and t['sign']==trial['sign'])
        curvature=D(reference_trial['remainder_J_decimal'])
        ratio=abs(work_error)/curvature
        check(ratio<D('.01'),'coupled response resolves original reference curvature')
        increments=[p-b for p,b in zip(x,xb,strict=True)]
        native=trial['delta_kappa']+[trial['delta_fraction']]
        relative=max(abs(dec(n)-r)/abs(r) for n,r in zip(native,increments,strict=True))
        check(relative<D('2e-13'),'coupled coefficient increments independently match')
        fields=[]
        for name in ('temp','salt','u','v','Nsqr','energy','mean','production'):
            response_name='delta_'+name
            exact=[p-b for p,b in zip(value[name],base[name],strict=True)]
            errs=[abs(dec(n)-r) for n,r in zip(trial['response'][response_name],exact,strict=True)]
            scale=max(abs(v) for v in exact)
            relative_field=max(errs)/scale if scale else D(0)
            check(relative_field<D('2e-13') if scale else max(errs)==0,'coupled finite field '+name)
            fields.append(dict(field=name,relative_error=float(relative_field)))
        rows.append(dict(family=trial['family'],epsilon=trial['epsilon'],sign=trial['sign'],
            iterations=iteration,normalized_reference_residual_decimal=str(error),
            reference_change_J_decimal=str(change),response_error_J_decimal=str(work_error),
            error_to_curvature_ratio=float(ratio),coefficient_increment_relative_error=float(relative),
            limiting_reserve_decimal=str(value['background_remaining'][2]),fields=fields))
    result.update(status='verified',coupled_increment_root_admitted=True,trials=rows,
        maximum_response_error_J=max(abs(float(r['response_error_J_decimal'])) for r in rows),
        maximum_error_to_curvature_ratio=max(r['error_to_curvature_ratio'] for r in rows),
        local_Taylor_orders=parent['Taylor_orders'],independent_precision=90,
        decision='Coupled binary64increment solves preserve the native baseline reserve and resolve original-radius local curvature. Admit a full selected37step compensated-response experiment; original native Taylor/reverse/adoption gates remain failed or unadmitted.',
        scope='Independent90digit augmented moments and absolute residual-preserving roots, initialized at baseline without producer increments. Shared frozen CN/root equations. Conditional first limiting native substep only.',
        original_full37step_native_Taylor_gate_cleared=False)


try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START)
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','coupled_increment_root_admitted','maximum_response_error_J','maximum_error_to_curvature_ratio','reference_evaluations','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
