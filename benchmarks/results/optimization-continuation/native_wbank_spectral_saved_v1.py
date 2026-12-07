"""Admit the spectral oracle against saved Radau-verified transport pilots."""
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from native_wbank_spectral_audit_v1 import build_auditor

B=Path(__file__).resolve().parent
SP=B/'native-wbank-spectral-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-wbank-spectral-saved-v1.json'
assert not OUT.exists();START=time.perf_counter()
result=dict(status='running',checks=0,native_pairs=0,column_pairs=0,new_model_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:return {n:data[n] for n in data.files}


def check(value,name):
    result['checks']+=1;assert bool(value),name


try:
    checked(SPEC['oracle'])
    audit,column=build_auditor(SPEC['physical_helper'],SPEC['column_helper'],SPEC['solver_helper'],SPEC['eos'],check,checked)
    native_proof=json.loads(checked(SPEC['native_verification']).read_text());assert native_proof['status']=='verified'
    raw=json.loads(checked(native_proof['parent']).read_text())
    for case in raw['cases']:
        expected=next(c for c in native_proof['cases'] if c['label']==case['label'])['summary']
        summary=audit(read(case['initial']),read(case['endpoint']),case['settings'],SPEC['PE_recovery_bound_J'])
        for name,value in expected.items():check(np.isclose(summary[name],value,rtol=1e-6,atol=1e-7),'spectral native audit matches saved Radau '+name)
        result['native_pairs']+=1
    old=json.loads(checked(SPEC['column_verification']).read_text());assert old['status']=='verified'
    primary=json.loads(checked(old['parent']).read_text());data=read(primary['arrays'])
    native_ref=json.loads(checked(primary['native_reference']).read_text());settings=native_ref['settings']
    constants={}
    import ast
    for node in ast.parse(checked(SPEC['eos']).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),SPEC['eos']['path'],'eval'),{},constants)
    solver=dict(np=np,LD=np.longdouble)
    nodes=[n for n in ast.parse(checked(SPEC['solver_helper']).read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'matrix','solve'}]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),SPEC['solver_helper']['path'],'exec'),solver)
    for case in primary['cases']:
        label=case['label'];geometry=[data[n].astype(np.longdouble) for n in ('h','d','z','limit','width')]
        summary=column['audit'](data[label+'-before'],data[label+'-after'],data[label+'-aux'],case['alpha_tke'],case['dt_seconds'],*geometry,float(data['area']),settings,constants,solver,SPEC['PE_recovery_bound_J'])
        expected=next(c for c in old['cases'] if c['label']==label)['physical']
        for name in ('PE_gain_J','physical_shear_J','TKE_heat_J','remaining_TKE_J','bank_relative_error'):check(np.isclose(summary[name],expected[name],rtol=1e-6,atol=1e-7),'spectral column audit matches saved Radau '+name)
        result['column_pairs']+=1
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),oracle=SPEC['oracle'],
        scope='Spectral replacement of the forced-linear Radau moment calculation only. All source/root/energy/native dense/PE checks and tolerances remain unchanged. Saved six column and three full-native Radau-verified pilot states reused; no model or AD work.',
        decision='Weighted-symmetric spectral energy oracle agrees with saved Radau-verified pilots and is admitted for source-compatible full-hour physics reconstruction.')
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result.get(k) for k in ('status','native_pairs','column_pairs','seconds','error')}),flush=True)
