"""Independent full native hour and background-depletion reconstruction."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np
from scipy.optimize import brentq
from native_wbank_spectral_audit_v1 import spectral_reference

B=Path(__file__).resolve().parent
SP=B/'native-background-hour-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-hour-saved-v1.json'
assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,levels=[],pairs_checked=0,new_native_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def check(condition,name):
    result['checks']+=1;assert bool(condition),name


def functions(item,names,scope):
    p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen independent functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),scope)


def run():
    checked(SPEC['producer']);parent=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text());checked(parent['producer'])
    check(parent['producer']==primary['producer'] and parent['status']=='measured' and parent['stage']=='complete' and parent['new_native_steps']==1764 and parent['reused_native_steps']==28 and parent['AD_calls']==0,'complete bounded matched prefix')
    guard=json.loads(checked(SPEC['parent_guard']).read_text());check('status' not in guard and 'stop_reason' not in guard,'clean native guard')
    for n in ('policy','primitive','simulation_helper','carry_helper','physical_helper','physical_helper_origin','accounting_helper'):checked(primary[n])
    for item in primary['native_sources']:checked(item)
    local=json.loads(checked(primary['local_verification']).read_text());check(local['status']=='verified' and local['full_native_products_admitted'],'verified local native prerequisite')
    local_raw=json.loads(checked(local['parent']).read_text());original=read(local_raw['baseline_input'])
    calibration=json.loads(checked(primary['spectral_verification']).read_text());checked(calibration['oracle']);cal=json.loads(checked(calibration['specification']).read_text())
    solver=dict(np=np,LD=LD);functions(cal['solver_helper'],{'matrix','solve','shear_source'},solver);functions(cal['column_helper'],{'bank_flux'},solver)
    constants={}
    for node in ast.parse(checked(cal['eos']).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),cal['eos']['path'],'eval'),{},constants)
    physics=dict(np=np,LD=LD,check=check,brentq=brentq,spectral_reference=spectral_reference);functions(primary['physical_helper'],{'audit_pair'},physics)
    functions(primary['accounting_helper'],{'allocation','background_gates'},globals());functions(primary['gate_helper'],{'gates'},globals());functions(primary['source_gate_helper'],{'source_gates'},globals())
    prefix_proof=json.loads(checked(primary['prefix_verification']).read_text());check(prefix_proof['status']=='verified' and prefix_proof['depletion_prefix_admitted'],'verified frozen prefix')
    prefix=json.loads(checked(prefix_proof['parent']).read_text());prefix_spec=json.loads(checked(prefix['specification']).read_text())
    for name in ('policy','primitive','physical_helper','physical_criteria','accounting_helper','gate_helper','source_gate_helper'):check(primary[name]==prefix_spec[name],'unchanged verified prefix dependency '+name)
    result['new_pairs_audited']=0;result['reused_verified_pairs']=0
    trial=dict(label='depletion-prefix',surface_temperature_flux=primary['surface_temperature_flux'])
    initial_bg=float(np.max(original['research_background_energy'][2:4,2:4,:-1]))
    for level_index,(spec,level) in enumerate(zip(primary['levels'],parent['levels'],strict=True)):
        count,dt=spec['steps'],spec['dt_seconds'];settings=level['settings']
        check(level['steps']==count and level['completed_steps']==count and level['dt_seconds']==settings['dt_tracer']==settings['dt_mom']==dt and count*dt==primary['horizon_seconds'],'exact matched resolutions/horizon')
        for n,v in settings.items():
            if n not in ('dt_mom','dt_tracer','runlen'):check(v==local_raw['settings'][n],'same physical setting '+n)
        for n in ('runtime','versions','native_extensions','cpu_affinity'):check(level['provenance'][n]==local_raw['provenance'][n],'same runtime '+n)
        with zipfile.ZipFile(level['provenance']['source_snapshot']) as z:check({n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}==level['provenance']['source_sha256'],'complete native source archive')
        initial=read(level['initial']);check(initial.keys()==original.keys() and len(initial)==150 and all(np.array_equal(initial[n],original[n]) for n in initial),'same150field initial state')
        rows=[json.loads(line) for line in checked(level['journal']).read_text().splitlines()];check(len(rows)==count,'complete journal')
        cached=[json.loads(line) for line in checked(prefix['levels'][level_index]['journal']).read_text().splitlines()];check(len(cached)==primary['prefix_steps'][level_index],'verified prefix length')
        a=initial;last=level['initial'];metrics=[];zero=[];depleted=[]
        for index,row in enumerate(rows):
            check(row['step']==index+1 and row['input']==last,'adjacent complete-state journal')
            b=read(row['endpoint']);check(float(b['time'])==(index+1)*dt and int(b['itt'])==index+1,'exact native step clock')
            if index<len(cached):
                old=cached[index];check(row['reused'] and all(row[name]==old[name] for name in ('step','input','endpoint','physical')),'exact cached verified physical pair')
                physical=old['physical'];result['reused_verified_pairs']+=1
            else:
                check(not row['reused'],'new requested native pair')
                physical=physics['audit_pair'](a,b,settings,trial,primary['physical_criteria'],solver,constants);result['new_pairs_audited']+=1
            for n,v in physical.items():
                if isinstance(v,(int,float)):check(np.isclose(v,row['physical'][n],rtol=1e-12,atol=1e-6),'independent physical monitor '+n)
                else:check(v==row['physical'][n],'independent branch monitor '+n)
            if all(v=='zero_flux' for v in physical['background_branches']):zero.append(index+1)
            if physical['minimum_interior_background_energy']<=500*np.finfo(float).eps*initial_bg:depleted.append(index+1)
            metrics.append(physical);result['pairs_checked']+=1;a,last=b,row['endpoint']
        check(last==level['final'] and float(a['time'])==primary['horizon_seconds'],'terminal state identity')
        totals=allocation(metrics)
        for n,v in totals.items():check(np.isclose(v,level['allocation'][n],rtol=1e-12,atol=1e-6),'independent window allocation '+n)
        rho=LD(settings['rho_0']);g=LD(settings['grav']);bt=LD(constants['betaT']);bs=LD(constants['betaS']);t0,t1=int(initial['tau']),int(a['tau'])
        h=initial['dzt'].astype(LD);z=initial['zt'].astype(LD);volume=initial['area_t'][2:4,2:4,None].astype(LD)*h
        delta_t=a['temp'][2:4,2:4,:,t1].astype(LD)-initial['temp'][2:4,2:4,:,t0].astype(LD);delta_s=a['salt'][2:4,2:4,:,t1].astype(LD)-initial['salt'][2:4,2:4,:,t0].astype(LD)
        pe=rho*g*np.sum((-bt*delta_t+bs*delta_s)*volume*z)
        check(abs(pe-LD(totals['PE_change_J']))<=count*LD(primary['physical_criteria']['PE_recovery_bound_J']),'independent direct endpoint finite PE')
        boundary=-g*rho*bt*z[-1]*LD(primary['horizon_seconds'])*LD(primary['surface_temperature_flux'])*np.sum(initial['area_t'][2:4,2:4].astype(LD))
        check(abs(boundary-LD(totals['boundary_PE_input_J']))<=count*LD(primary['physical_criteria']['PE_recovery_bound_J']),'whole-window prescribed boundary input')
        bg_bound=float(500*np.finfo(float).eps*sum(abs(LD(m[n])) for m in metrics for n in ('initial_background_J','remaining_background_J','background_work_J')))
        check(np.isclose(bg_bound,level['background_recovery_bound_J'],rtol=1e-12,atol=1e-12),'background numerical recovery bound')
        post=float(sum(LD(m['physical_work_J']) for index,m in enumerate(metrics,1) if depleted and index>min(depleted)))
        check(depleted and zero and post>0 and level['first_roundoff_depleted_step']==min(depleted) and level['zero_flux_steps']==zero and np.isclose(level['post_depletion_physical_work_J'],post,rtol=1e-12,atol=1e-6),'background depletion and continuing physical turbulence')
        result['levels'].append(dict(**spec,allocation=totals,background_recovery_bound_J=bg_bound,first_roundoff_depleted_step=min(depleted),zero_flux_steps=zero,post_depletion_physical_work_J=post,maximum_internal_cap_fraction=max(m['maximum_internal_cap_fraction'] for m in metrics)))
    check(result['pairs_checked']==1792 and result['new_pairs_audited']==1764 and result['reused_verified_pairs']==28,'all1792native pairs covered with exact verified-prefix reuse')
    allocations=[l['allocation'] for l in result['levels']];temporal=gates(allocations,allocations[-1]);temporal.pop('hourly_comparison');source=source_gates(allocations);bg=background_gates(allocations,[l['background_recovery_bound_J'] for l in result['levels']])
    check(temporal['passed']==parent['temporal_gates']['passed'] and source['passed']==parent['source_gates']['passed'] and bg['passed']==parent['background_gates']['passed'],'independent numerical decisions agree')
    result.update(status='verified',temporal_gates=temporal,source_gates=source,background_gates=bg,native_hour_accuracy_admitted=bool(temporal['passed'] and source['passed'] and bg['passed']),new_native_pairs=1764)


try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,
        scope='Exact3600snative V6response at original256/512/1024steps,150fields/pair and28verified prefix pairs reused. Original physical/source gates plus separate own-background screen. No hour products, useful finite update, transition derivative or global claim.')
    OUT.write_text(json.dumps(result,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v))+'\n')
print(json.dumps({n:result.get(n) for n in ('status','native_hour_accuracy_admitted','pairs_checked','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
