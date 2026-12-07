"""Independent V6 finite-response physics, refinement and prediction checks."""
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
SP=B/'native-background-finite-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-finite-saved-v1.json'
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
    check(parent['producer']==primary['producer'] and parent['status']=='measured' and parent['stage']=='complete' and parent['new_native_steps']==1792 and parent['reused_native_steps']==0 and parent['AD_calls']==0,'complete bounded matched prefix')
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
    baseline=json.loads(checked(primary['baseline_verification']).read_text());check(baseline['status']=='verified' and baseline['native_hour_accuracy_admitted'],'verified canonical baselines')
    sensitivity=json.loads(checked(primary['sensitivity_verification']).read_text());check(sensitivity['status']=='verified' and not sensitivity['complete_hour_derivative_gate_passes'],'original nativebinary64failure retained')
    precision=json.loads(checked(primary['precision_verification']).read_text());check(precision['status']=='verified' and precision['independent_highprecision_reference_passes'],'independent original-scale weak-background reference')
    result['new_pairs_audited']=0;result['reused_verified_pairs']=0
    trial=dict(label='finite-shear',surface_temperature_flux=primary['surface_temperature_flux'])
    initial_bg=float(np.max(original['research_background_energy'][2:4,2:4,:-1]))
    for level_index,(spec,level) in enumerate(zip(primary['levels'],parent['levels'],strict=True)):
        count,dt=spec['steps'],spec['dt_seconds'];settings=level['settings']
        check(level['steps']==count and level['completed_steps']==count and level['dt_seconds']==settings['dt_tracer']==settings['dt_mom']==dt and count*dt==primary['horizon_seconds'],'exact matched resolutions/horizon')
        for n,v in settings.items():
            if n not in ('dt_mom','dt_tracer','runlen'):check(v==local_raw['settings'][n],'same physical setting '+n)
        for n in ('runtime','versions','native_extensions','cpu_affinity'):check(level['provenance'][n]==local_raw['provenance'][n],'same runtime '+n)
        with zipfile.ZipFile(level['provenance']['source_snapshot']) as z:check({n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}==level['provenance']['source_sha256'],'complete native source archive')
        initial=read(level['initial']);check(initial.keys()==original.keys() and len(initial)==150,'complete150initial fields')
        for name in initial:
            if name=='u':check(np.allclose(initial[name],original[name].astype(LD)*np.exp(LD(primary['log_shear_change'])),rtol=5e-16,atol=1e-16),'independent initial shear control')
            else:check(np.array_equal(initial[name],original[name]),'unchanged initial '+name)
        rows=[json.loads(line) for line in checked(level['journal']).read_text().splitlines()];check(len(rows)==count,'complete journal')
        a=initial;last=level['initial'];metrics=[];zero=[];depleted=[]
        for index,row in enumerate(rows):
            check(row['step']==index+1 and row['input']==last,'adjacent complete-state journal')
            b=read(row['endpoint']);check(float(b['time'])==(index+1)*dt and int(b['itt'])==index+1,'exact native step clock')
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
    check(result['pairs_checked']==1792 and result['new_pairs_audited']==1792 and result['reused_verified_pairs']==0,'all1792native pairs covered with exact verified-prefix reuse')
    allocations=[l['allocation'] for l in result['levels']];temporal=gates(allocations,allocations[-1]);temporal.pop('hourly_comparison');source=source_gates(allocations);bg=background_gates(allocations,[l['background_recovery_bound_J'] for l in result['levels']])
    check(temporal['passed']==parent['temporal_gates']['passed'] and source['passed']==parent['source_gates']['passed'] and bg['passed']==parent['background_gates']['passed'],'independent numerical decisions agree')
    result.update(status='verified',temporal_gates=temporal,source_gates=source,background_gates=bg,native_hour_accuracy_admitted=bool(temporal['passed'] and source['passed'] and bg['passed']),new_native_pairs=1792)
    bank=LD(result['levels'][0]['allocation']['initial_bank_J']);jac=np.array(sensitivity['allocation_derivatives_per_initial_bank'],dtype=LD)
    allocation_names=('PE_gain_J','physical_shear_J','heat_J','remaining_TKE_J','physical_work_J','background_work_J','remaining_background_J')
    target='physical_work_J';target_row=4;delta=LD(primary['log_shear_change']);predicted=jac[target_row,2]*delta
    coarse=result['levels'][0]['allocation'];basecoarse=baseline['levels'][0]['allocation']
    predictions=[]
    for row,name in enumerate(allocation_names):
        change=(LD(coarse[name])-LD(basecoarse[name]))/bank;prediction=jac[row,2]*delta;error=abs(change-prediction)
        predictions.append(dict(quantity=name,predicted_change_per_initial_bank=float(prediction),achieved_change_per_initial_bank=float(change),remainder_per_initial_bank=float(error),error_fraction_of_prediction=float(error/abs(prediction)) if prediction else None))
    target_prediction=predictions[target_row];direction=target_prediction['achieved_change_per_initial_bank']*target_prediction['predicted_change_per_initial_bank']>0
    prediction_pass=bool(LD(target_prediction['remainder_per_initial_bank'])<=LD(primary['finite_trial_criteria']['maximum_prediction_error_fraction'])*abs(predicted))
    effects=[(LD(l['allocation'][target])-LD(b['allocation'][target]))/bank for l,b in zip(result['levels'],baseline['levels'],strict=True)]
    contamination=abs(effects[0]-effects[-1]);numerical_pass=bool(contamination<=LD(primary['finite_trial_criteria']['maximum_numerical_error_fraction'])*abs(predicted))
    raw_sensitivity=json.loads(checked(sensitivity['parent']).read_text());Taylor=[]
    for radius in primary['cached_Taylor_scales']:
        sample=next(r for r in raw_sensitivity['FD'] if r['control']==2 and r['epsilon']==radius);response=next(r for r in sample['responses'] if r['sign']==1)
        cached=[json.loads(line) for line in checked(response['journal']).read_text().splitlines()]
        check(len(cached)==256,'verified cached Taylor trajectory length');a=read(response['initial']);b=read(response['endpoint'])
        for name in a:
            if name=='u':check(np.allclose(a[name],original[name].astype(LD)*np.exp(LD(radius)),rtol=5e-16,atol=1e-16),'cached exact shear ray')
            else:check(np.array_equal(a[name],original[name]),'cached fixed initial '+name)
        totals=allocation([r['physical'] for r in cached]);change=(LD(totals[target])-LD(basecoarse[target]))/bank;prediction=jac[target_row,2]*LD(radius)
        # Endpoint PE minus explicit boundary input and spent background independently recover cumulative physical work.
        t0,t1=int(a['tau']),int(b['tau']);volume=a['area_t'][2:4,2:4,None].astype(LD)*a['dzt'].astype(LD);width=a['dzw'].astype(LD).copy();width[-1]/=2
        pe=LD(settings['rho_0'])*LD(settings['grav'])*np.sum((-LD(constants['betaT'])*(b['temp'][2:4,2:4,:,t1].astype(LD)-a['temp'][2:4,2:4,:,t0].astype(LD))+LD(constants['betaS'])*(b['salt'][2:4,2:4,:,t1].astype(LD)-a['salt'][2:4,2:4,:,t0].astype(LD)))*volume*a['zt'].astype(LD))
        background_work=LD(settings['rho_0'])*np.sum((a['research_background_energy'][2:4,2:4].astype(LD)-b['research_background_energy'][2:4,2:4].astype(LD))*a['area_t'][2:4,2:4,None].astype(LD)*width)
        check(abs(pe-LD(totals['boundary_PE_input_J'])-background_work-LD(totals[target]))<=LD('464.8836089478129')*256,'independent cached endpoint work')
        Taylor.append(dict(log_shear_change=radius,predicted_change_per_initial_bank=float(prediction),achieved_change_per_initial_bank=float(change),remainder_per_initial_bank=float(abs(change-prediction)),journal=response['journal'],reused_verified_physical_pairs=256))
    Taylor.append(dict(log_shear_change=float(delta),predicted_change_per_initial_bank=float(predicted),achieved_change_per_initial_bank=float(effects[0]),remainder_per_initial_bank=target_prediction['remainder_per_initial_bank']))
    orders=[]
    for first,second in zip(Taylor,Taylor[1:]):
        order=float(np.log(LD(second['remainder_per_initial_bank'])/LD(first['remainder_per_initial_bank']))/np.log(LD(second['log_shear_change'])/LD(first['log_shear_change'])))
        orders.append(dict(first=first['log_shear_change'],second=second['log_shear_change'],order=order,passed=order>=primary['finite_trial_criteria']['minimum_Taylor_order']))
    passes=bool(direction and prediction_pass and numerical_pass and all(row['passed'] for row in orders) and result['native_hour_accuracy_admitted'])
    result.update(finite_trial_passes=passes,finite_target=target,finite_predictions=predictions,finite_prediction_pass=prediction_pass,finite_direction_pass=direction,numerical_effects_per_initial_bank=[float(v) for v in effects],numerical_contamination_per_initial_bank=float(contamination),numerical_contamination_fraction_of_prediction=float(contamination/abs(predicted)),numerical_effect_pass=numerical_pass,Taylor=Taylor,Taylor_orders=orders,reused_verified_Taylor_pairs=512,native_binary64_FD_gate_remains_failed=True)



try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,
        scope='Exact3600snative V6finite+0.005logshear response at original256/512/1024steps with all150fields,1792new physicalpairs and512verified cached Taylorpairs reused. Fixed background funds. Targetphysicalwork uses original10percent prediction/1percent numericaleffect/Taylor1.8criteria plus unchanged physical/source/time and own-background screens. Other bank allocation predictions reported without extending target acceptance. No fitting, uncertaintyscale, transition/global/nonlinear claim; original nativebinary64 FDfailure remains.')
    OUT.write_text(json.dumps(result,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v))+'\n')
print(json.dumps({n:result.get(n) for n in ('status','native_hour_accuracy_admitted','pairs_checked','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
