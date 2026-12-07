"""Distinguish saved transient import FD curvature from tangent error."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

B=Path(__file__).resolve().parent
SP=B/'native-wbank-import-curvature-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-wbank-import-curvature-v1.json'
assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,clocks=[],new_model_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:return {n:data[n] for n in data.files}


def check(value,name):
    result['checks']+=1;assert bool(value),name


try:
    verified=json.loads(checked(SPEC['verification']).read_text())
    check(verified['status']=='verified' and verified['complete_hour_derivative_gate_passes'],'verified exact-hour derivative evidence')
    parent=json.loads(checked(verified['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text())
    producer=checked(verified['producer'])
    reference=read(primary['normalization_reference']);tref=int(reference['tau'])
    settings=parent['settings'];energy=reference['tke'][2:4,2:4,:,tref].astype(LD)
    coefficient=LD(settings['c_k'])*np.sqrt(2/reference['Nsqr'][2:4,2:4,:,tref].astype(LD))*energy
    scope=dict(np=np,LD=LD,settings=settings,energy_reference=energy,coefficient_reference=coefficient,check=check)
    nodes=[n for n in ast.parse(producer.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {'features','observer_product'}]
    check(len(nodes)==2,'frozen independent physical observer functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(producer),'exec'),scope)
    physics=json.loads(checked(primary['physics_verification']).read_text());raw_physics=json.loads(checked(physics['parent']).read_text())
    canonical=[json.loads(line) for line in checked(raw_physics['levels'][0]['journal']).read_text().splitlines()]
    datasets={}
    for epsilon in SPEC['scales']:
        sample=next(r for r in parent['FD'] if r['control']==SPEC['control'] and r['epsilon']==epsilon)
        datasets[epsilon]={r['sign']:[json.loads(line) for line in checked(r['journal']).read_text().splitlines()] for r in sample['responses']}
    large,small=map(LD,SPEC['scales']);ratio=(small/large)**2
    for step in SPEC['steps']:
        state=read(canonical[step-1]['endpoint'])
        saved=read(parent['baseline_tangents'][step-1]['arrays'])
        tangent={n.split('__',1)[1]:v for n,v in saved.items() if n.startswith(f"c{SPEC['control']}__")}
        target=scope['observer_product'](state,tangent)[140:156].astype(LD)
        fds=[]
        for epsilon in SPEC['scales']:
            plus=scope['features'](read(datasets[epsilon][1][step-1]['endpoint']))[140:156].astype(LD)
            minus=scope['features'](read(datasets[epsilon][-1][step-1]['endpoint']))[140:156].astype(LD)
            fds.append((plus-minus)/(2*LD(epsilon)))
        coarse_error,fine_error=[value-target for value in fds]
        truncation_residual=np.linalg.norm(fine_error-ratio*coarse_error)
        reference_error=max(np.linalg.norm(fine_error),np.linalg.norm(ratio*coarse_error))
        consistency=float(truncation_residual/reference_error) if reference_error>0 else 0.
        extrapolated=(fds[1]-ratio*fds[0])/(1-ratio)
        extrapolation_error=float(np.linalg.norm(extrapolated-target))
        budget=1e-8+.002*float(np.linalg.norm(target))
        explained=bool(consistency<=SPEC['diagnostic_criteria']['maximum_epsilon_squared_vector_residual_fraction'] and extrapolation_error<=SPEC['diagnostic_criteria']['maximum_extrapolation_original_budget_fraction']*budget)
        result['clocks'].append(dict(step=step,time_seconds=step*14.0625,
            original_coarse_budget_passes=bool(np.linalg.norm(coarse_error)<=budget),original_fine_budget_passes=bool(np.linalg.norm(fine_error)<=budget),
            coarse_error_norm=float(np.linalg.norm(coarse_error)),fine_error_norm=float(np.linalg.norm(fine_error)),
            epsilon_squared_vector_residual_fraction=consistency,Richardson_error_norm=extrapolation_error,
            original_group_budget=budget,curvature_explains_gap=explained))
    transient=[r for r in result['clocks'] if r['step']!=256]
    check(len(transient)==8 and all(not r['original_coarse_budget_passes'] and r['original_fine_budget_passes'] for r in transient),'original transient failures and fine-scale passes preserved')
    explained=bool(all(r['curvature_explains_gap'] for r in result['clocks']))
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),verification=SPEC['verification'],
        finite_difference_curvature_supported=explained,
        decision='Saved vector errors scale quadratically and the two-scale extrapolation agrees with the tangent.' if explained else 'The saved scales do not explain the transient gap; isolate the observer/operator before extending claims.',
        scope='Diagnostic using only original saved0.001/0.0003shear-control samples and independent physical observer derivatives. Richardson is a discriminator, not replacement of any original gate. Coarse import-group failures at steps101-108remain failed; exact-hour final gates retain their separately verified pass.')
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result.get(k) for k in ('status','finite_difference_curvature_supported','seconds','error')}),flush=True)
