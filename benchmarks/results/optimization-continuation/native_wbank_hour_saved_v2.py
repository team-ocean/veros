"""Saved complete-carry reconstruction of native transported-bank hour gates."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from native_wbank_spectral_audit_v1 import build_auditor

B=Path(__file__).resolve().parent
SP=Path(sys.argv[1]).resolve();assert SP.parent==B
SPEC=json.loads(SP.read_text());OUT=B/SPEC['output_file']
assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,levels=[],new_pairs_audited=0,reused_verified_pairs=0,new_model_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:return {n:data[n] for n in data.files}


def check(value,name):
    result['checks']+=1;assert bool(value),name


def functions(item,names,scope):
    p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen gate functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),scope)


try:
    parent=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text())
    checked(parent['producer']);check(parent['producer']==primary['producer'] and parent['status']=='measured' and parent['stage']=='complete','complete frozen native response')
    check(parent['mode']==primary['mode'] and parent['new_native_steps']==primary['budget']['maximum_new_native_steps'] and parent['AD_calls']==0,'exact declared native calls')
    guard=json.loads(checked(SPEC['parent_guard']).read_text())
    check('status' not in guard and 'stop_reason' not in guard and guard['resource_budget']['seconds']<=primary['budget']['timeout_seconds'],'clean bounded native worker')
    for n in ('policy','primitive','simulation_helper','carry_helper','oracle'):checked(primary[n])
    for item in primary['native_sources']:checked(item)
    calibrated=json.loads(checked(primary['oracle_verification']).read_text());check(calibrated['status']=='verified' and calibrated['oracle']==primary['oracle'],'Radau-calibrated spectral oracle')
    calibration=json.loads(checked(calibrated['specification']).read_text())
    audit,_=build_auditor(calibration['physical_helper'],calibration['column_helper'],calibration['solver_helper'],calibration['eos'],check,checked)
    old=json.loads(checked(primary['mechanism_verification']).read_text());check(old['status']=='verified','verified native mechanism')
    raw=json.loads(checked(old['parent']).read_text());first=next(c for c in raw['cases'] if c['label']=='empty-coupled')
    original=read(first['initial'])
    cached=[]
    if primary['mode']=='hour':
        prefix=json.loads(checked(primary['pilot_verification']).read_text());check(prefix['status']=='verified' and prefix['whole_batch_admitted'],'verified timing/prefix admission')
        cached=prefix['prefix_rows'];check(len(cached)==17,'complete verified17step prefix')
    for count,level in zip(primary['levels'],parent['levels'],strict=True):
        settings=level['settings'];dt=3600/count
        check(level['steps']==count and level['dt_seconds']==settings['dt_mom']==settings['dt_tracer']==dt,'original native resolutions')
        for name,value in settings.items():
            if name not in ('dt_mom','dt_tracer','runlen'):check(value==first['settings'][name],'same physics '+name)
        for key in ('runtime','versions','native_extensions','cpu_affinity'):check(level['provenance'][key]==first['provenance'][key],'runtime compatibility '+key)
        for name,digest in first['provenance']['source_sha256'].items():check(level['provenance']['source_sha256'][name]==digest,'unchanged native source '+name)
        initial=read(level['initial']);check(initial.keys()==original.keys() and len(initial)==145 and all(np.array_equal(initial[n],original[n]) for n in initial),'same full145field mixed-empty initial state')
        rows=[json.loads(line) for line in checked(level['journal']).read_text().splitlines()]
        end=primary['pilot_end_step'] if primary['mode']=='pilot' else count
        check(len(rows)==level['completed_steps']==end,'complete requested native horizon')
        last=level['initial'];a=initial;metrics=[];validated=[]
        for i,row in enumerate(rows):
            check(row['step']==i+1 and row['input']==last,'adjacent ordered full-carry journal')
            b=read(row['endpoint'])
            check(float(b['time'])==(i+1)*dt and int(b['itt'])==i+1,'exact native clock')
            if count==256 and i<len(cached):
                saved=cached[i]
                check(all(row[k]==saved[k] for k in ('step','input','endpoint')),'exact frozen verified prefix references')
                physical=saved['physical'];result['reused_verified_pairs']+=1
            else:
                physical=audit(a,b,settings,primary['PE_recovery_bound_J']);result['new_pairs_audited']+=1
            for name,value in physical.items():check(np.allclose(value,row['physical'][name],rtol=1e-6,atol=1e-7),'independent physical monitor '+name)
            metrics.append(physical);validated.append(dict(step=i+1,input=last,endpoint=row['endpoint'],physical=physical))
            a,last=b,row['endpoint']
        totals={n:float(sum(LD(m[n]) for m in metrics)) for n in ('PE_gain_J','actual_mixing_work_J','TKE_heat_J','physical_shear_J','KE_change_J','BE_heat_J','independent_recovery_bound_J','net_transport_J')}
        totals.update(initial_bank_J=metrics[0]['initial_bank_J'],remaining_TKE_J=metrics[-1]['remaining_TKE_J'])
        totals['per_interface_import_J']=[float(sum(LD(m['per_interface_import_J'][i]) for m in metrics)) for i in range(4)]
        for name,value in totals.items():check(np.allclose(value,level['allocation'][name],rtol=1e-12,atol=1e-6),'independent full-horizon allocation '+name)
        check(abs(totals['initial_bank_J']+totals['physical_shear_J']-totals['PE_gain_J']-totals['TKE_heat_J']-totals['remaining_TKE_J'])<=totals['independent_recovery_bound_J'],'complete horizon energy recovery')
        initial_n=initial['Nsqr'][2:4,2:4,:-1,int(initial['tau'])]
        feedback=float(np.max(abs(a['Nsqr'][2:4,2:4,:-1,int(a['tau'])]/initial_n-1)))
        check(feedback==level['stratification_change'],'independent stratification observer')
        cap=max(m['maximum_internal_cap_fraction'] for m in metrics)
        check(cap==level['maximum_internal_cap_fraction'] and cap<1,'inactive caps over complete horizon')
        result['levels'].append(dict(steps=count,completed_steps=end,allocation=totals,stratification_change=feedback,maximum_internal_cap_fraction=cap,initial=level['initial'],final=level['final'],journal=level['journal']))
        check(last==level['final'],'terminal full-carry identity')
        if primary['mode']=='pilot':result['prefix_rows']=validated
    if primary['mode']=='pilot':
        level=parent['levels'][0];check(len(level['cycle_seconds'])==16 and sum(level['cycle_seconds'])<=guard['resource_budget']['seconds'],'measured16cycle timing within guard')
        rate=max(2*float(np.mean(level['cycle_seconds'])),max(level['cycle_seconds']))
        forecast=15+1775*rate+3*level['setup_compile_seconds']
        check(np.isclose(forecast,parent['projected_remaining_guarded_seconds'],rtol=1e-12),'timing forecast reconstructed')
        admitted=bool(forecast<=primary['admission']['maximum_remaining_guarded_seconds'])
        check(admitted==parent['whole_batch_admitted'],'batch cost admission parity')
        result.update(projected_remaining_guarded_seconds=forecast,whole_batch_admitted=admitted)
    else:
        gate_scope=dict(np=np,LD=LD);functions(primary['gate_helper'],{'gates'},gate_scope)
        functions(primary['allocation_helper'],{'source_gates'},gate_scope)
        allocations=[r['allocation'] for r in result['levels']]
        temporal=gate_scope['gates'](allocations,allocations[-1]);temporal.pop('hourly_comparison')
        source=gate_scope['source_gates'](allocations)
        check(temporal['passed']==parent['temporal_gates']['passed'] and source['passed']==parent['source_transfer_gates']['passed'],'original independent temporal/source decisions agree')
        check(result['new_pairs_audited']==1775 and result['reused_verified_pairs']==17,'all1792transitions covered without reauditing verified prefix')
        temporal['scope']='Original native transported-bank256/512/1024common-hour accuracy. Single3600scomparison not rerun; historical coarse failures retained.'
        result.update(temporal_gates=temporal,source_transfer_gates=source,common_hour_accuracy_passes=bool(temporal['passed'] and source['passed']))
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
        scope='Exact native V4mixed-empty transported-bank response, homogeneous stable uncapped linear-EOS tile. Original physical/temporal/source criteria retained. Spectral oracle independently calibrated on saved Radau states. No transported-bank AD or global adoption.',
        decision='Read whole_batch_admitted for pilot mode or common_hour_accuracy_passes for hour mode. A verified failed accuracy gate remains failed; passing admits only separately specified transported-bank physical products.')
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2,default=lambda value:value.item())+'\n')
print(json.dumps({k:result.get(k) for k in ('status','new_pairs_audited','reused_verified_pairs','whole_batch_admitted','common_hour_accuracy_passes','seconds','error')}),flush=True)
