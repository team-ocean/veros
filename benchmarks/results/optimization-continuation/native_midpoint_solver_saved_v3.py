"""Verify coarse native root repair and exact fine-carry preservation."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.linalg import expm

B=Path(__file__).resolve().parent
SP=B/'native-midpoint-solver-saved-v3-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-midpoint-solver-saved-v3.json'
assert not OUT.exists()
START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,cases=[],new_native_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:return {n:data[n] for n in data.files}


def check(condition,name):
    result['checks']+=1
    assert bool(condition),name


def functions(item,names,scope):
    path=checked(item)
    nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen independent functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)


try:
    checked(SPEC['producer'])
    parent=json.loads(checked(SPEC['parent']).read_text());checked(parent['producer'])
    primary=json.loads(checked(parent['specification']).read_text())
    check(parent['status']=='measured' and parent['native_steps']==2 and parent['stage']=='complete','complete repaired native steps')
    for item in primary['native_sources']:checked(item)
    checked(primary['policy']);checked(primary['primitive'])
    diagnosis=json.loads(checked(primary['solver_diagnosis']).read_text())
    check(diagnosis['status']=='verified_failure' and diagnosis['selected_coarse_iterations']==512,'evidence selected coarse repair')
    previous=json.loads(checked(primary['fine_native_reference']).read_text())
    old=next(r for r in previous['cases'] if r['label']=='predicted_shear')
    fine_a,fine_b=read(old['initial']),read(old['endpoint'])
    fine_column=json.loads(checked(primary['column_pilot']).read_text())
    fine=read(fine_column['pilot_trajectory'])['states'][0,1]
    hour=json.loads(checked(primary['column_hour']).read_text())
    coarse=read(next(r['trajectory'] for r in hour['levels'] if r['steps']==1))['states'][1]
    constants={};eos=checked(SPEC['eos'])
    for node in ast.parse(eos.read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),str(eos),'eval'),{},constants)
    solver=dict(np=np,LD=LD);functions(SPEC['solver'],{'matrix','solve','shear_source'},solver)
    scope=dict(np=np,LD=LD,check=check,checked=checked,expm=expm,ast=ast)
    functions(SPEC['native_audit'],{'column_oracle','audit_native'},scope)
    column=scope['column_oracle'](SPEC['column_audit'])
    for case in parent['cases']:
        a,b=read(case['initial']),read(case['endpoint'])
        check(a.keys()==fine_a.keys() and all(np.array_equal(a[n],fine_a[n]) for n in a),'same full initial carry')
        for name,value in case['settings'].items():
            if name not in ('dt_mom','dt_tracer','runlen'):check(value==old['settings'][name],'same physics '+name)
        summary=scope['audit_native'](a,b,case['settings'],read(case['credited_source'])['rate'],solver,solver['shear_source'],column,constants,LD(primary['unchanged_criteria']['PE_work_absolute_recovery_J']))
        expected=fine if case['label']=='predicted_shear' else coarse
        for index,name in enumerate(('temp','salt','u','v','tke','Nsqr')):
            tolerance=1e-15 if name=='tke' else 1e-14 if name=='Nsqr' else 1e-11
            check(np.allclose(b[name][2:4,2:4,:,int(b['tau'])],expected[index],rtol=1e-11,atol=tolerance),'independent frozen column agreement '+name)
        if case['label']=='predicted_shear':
            check(all(np.array_equal(b[n],fine_b[n]) for n in b),'fine all145fields exactly unchanged')
        result['cases'].append(dict(label=case['label'],summary=summary,initial=case['initial'],endpoint=case['endpoint']))
    guard=json.loads(checked(SPEC['parent_guard']).read_text())
    check('status' not in guard and 'stop_reason' not in guard,'clean repaired native guard')
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],fine_carry_bitwise_preserved=True,
                  decision='Evidence-selected coarse iteration repair passes original native source/root/equation/energy checks and matches the converged column; all145fine endpoint fields are bitwise preserved. Coarse temporal failure remains. Admit native original-resolution full-hour validation with this policy; no AD/adoption follows.')
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','checks','seconds','error')}),flush=True)
