"""Refined smaller-radius admission with the larger-radius failure preserved."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from native_wbank_spectral_audit_v1 import build_auditor

ROOT = Path(__file__).resolve().parent
SP = ROOT/'native-wbank-finite-refinement-saved-v1-specification.json'
SPEC = json.loads(SP.read_text())
OUT = ROOT/'native-wbank-finite-refinement-saved-v1.json'
assert not OUT.exists()
START = time.perf_counter()
LD = np.longdouble
result = dict(status='running',checks=0,physical_pairs_checked=0,new_model_steps=0,AD_calls=0,levels=[])


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path']) == item, item['path']
    return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:
        return {n:data[n] for n in data.files}


def check(condition,name):
    result['checks'] += 1
    assert bool(condition),name


def functions(item,names,scope):
    path = checked(item)
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes) == len(names),'frozen independent functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)


def run():
    parent = json.loads(checked(SPEC['parent']).read_text())
    primary = json.loads(checked(parent['specification']).read_text())
    check(parent['producer'] == primary['producer'],'frozen producer')
    checked(parent['producer'])
    check(parent['status'] == 'measured' and parent['stage'] == 'complete' and parent['new_native_steps'] == 1536 and parent['AD_calls'] == 0,'complete ordinary trials')
    guard = json.loads(checked(SPEC['parent_guard']).read_text())
    check('stop_reason' not in guard and 'status' not in guard and guard['resource_budget']['seconds'] <= primary['budget']['timeout_seconds'],'clean resource guard')
    for item in primary['native_sources']: checked(item)
    for n in ('policy','primitive','simulation_helper','carry_helper','oracle'): checked(primary[n])
    baseline = json.loads(checked(primary['baseline_verification']).read_text())
    sensitivity = json.loads(checked(primary['sensitivity_verification']).read_text())
    check(baseline['status'] == sensitivity['status'] == 'verified' and baseline['temporal_gates']['passed'] and baseline['source_transfer_gates']['passed'] and sensitivity['complete_hour_derivative_gate_passes'],'verified baseline physics/source and derivative')
    base_parent = json.loads(checked(baseline['parent']).read_text())
    original = read(base_parent['levels'][0]['initial'])
    calibration=json.loads(checked(primary['oracle_verification']).read_text())
    check(calibration['status']=='verified' and calibration['oracle']==primary['oracle'],'calibrated coupled-bank oracle')
    cal_spec=json.loads(checked(calibration['specification']).read_text())
    audit,_=build_auditor(cal_spec['physical_helper'],cal_spec['column_helper'],cal_spec['solver_helper'],cal_spec['eos'],check,checked)
    bank = LD(baseline['levels'][0]['allocation']['initial_bank_J'])
    quantities = ('PE_gain_J','TKE_heat_J','physical_shear_J','BE_heat_J','KE_change_J','independent_recovery_bound_J')
    for trial,level in zip(primary['trials'],parent['levels'],strict=True):
        count,delta = trial['steps'],trial['log_shear_change']
        check(all(level[k] == v for k,v in trial.items()),'declared trial identity')
        settings = level['settings']
        check(settings['dt_mom'] == settings['dt_tracer'] == level['dt_seconds'] == 3600/count,'original timestep')
        for n,v in settings.items():
            if n not in ('dt_mom','dt_tracer','runlen'): check(v == base_parent['levels'][0]['settings'][n],'same physics '+n)
        for k in ('runtime','versions','native_extensions','cpu_affinity'):
            check(level['provenance'][k] == base_parent['levels'][0]['provenance'][k],'same runtime '+k)
        for n,digest in base_parent['levels'][0]['provenance']['source_sha256'].items():
            check(level['provenance']['source_sha256'][n] == digest,'same source '+n)
        initial = read(level['initial'])
        check(initial.keys() == original.keys() and len(initial) == 145,'all initial carry fields')
        for n in initial:
            expected = original[n].astype(LD)*np.exp(LD(delta)) if n == 'u' else original[n]
            if n == 'u': check(np.allclose(initial[n],expected,rtol=5e-16,atol=1e-16),'independent exponential shear control')
            else: check(np.array_equal(initial[n],expected),'unchanged initial '+n)
        rows = [json.loads(l) for l in checked(level['journal']).read_text().splitlines()]
        check(len(rows) == count,'all transitions captured')
        sums = {n:LD(0) for n in quantities}
        a,last,maximum_cap = initial,level['initial'],0.
        for index,row in enumerate(rows):
            check(row['step'] == index+1 and row['input'] == last,'adjacent ordered journal')
            b = read(row['endpoint'])
            check(a.keys() == b.keys() and all(a[n].shape == b[n].shape and a[n].dtype == b[n].dtype and np.isfinite(b[n]).all() for n in a),'complete finite carry')
            check(float(b['time']) == (index+1)*3600/count and int(b['itt']) == index+1,'exact clock')
            check(int(b['tau']) == int(a['taup1']) and int(b['taum1']) == int(a['tau']) and int(b['taup1']) == int(a['taum1']),'history rotation')
            check(int(b['carry_failure_code']) == 0 and int(b['carry_failed_iteration']) == -1,'native status')
            check(all(np.array_equal(b[n],initial[n]) for n in initial if n.startswith('diagnostic_')),'disabled diagnostics')
            physical = audit(a,b,settings,primary['PE_recovery_bound_J'])
            for n,v in physical.items(): check(np.allclose(v,row['physical'][n],rtol=1e-6,atol=1e-7),'independent physical monitor '+n)
            for n in quantities: sums[n] += LD(physical[n])
            maximum_cap = max(maximum_cap,physical['maximum_internal_cap_fraction'])
            result['physical_pairs_checked'] += 1
            a,last = b,row['endpoint']
        allocation = {n:float(v) for n,v in sums.items()}
        allocation.update(initial_bank_J=float(bank),remaining_TKE_J=physical['remaining_TKE_J'])
        check(last == level['final'] and float(a['time']) == 3600,'terminal state identity')
        for n,v in allocation.items(): check(np.isclose(v,level['allocation'][n],rtol=1e-12,atol=1e-6),'independent allocation '+n)
        check(maximum_cap < 1 and maximum_cap == level['maximum_internal_cap_fraction'],'inactive internal caps')
        check(abs(bank+sums['physical_shear_J']-sums['PE_gain_J']-sums['TKE_heat_J']-LD(allocation['remaining_TKE_J'])) <= sums['independent_recovery_bound_J']+LD(primary['PE_recovery_bound_J'])*count,'complete hour recovery')
        result['levels'].append(dict(**trial,allocation=allocation,maximum_internal_cap_fraction=maximum_cap))
    check(result['physical_pairs_checked'] == 1536,'all1536newnative refinement pairs independently checked')
    coarse_trial=json.loads(checked(SPEC['coarse_trial_verification']).read_text())
    checked(coarse_trial['parent'])
    check(coarse_trial['status']=='verified' and not coarse_trial['finite_trial_passes'],'original joint trial remains failed')
    check(coarse_trial['prediction'][0]['log_shear_change']==.005 and coarse_trial['prediction'][0]['finite_budget_passes'] and coarse_trial['prediction'][1]['log_shear_change']==.01 and not coarse_trial['prediction'][1]['finite_budget_passes'],'fixed declared radii and original prediction decisions')
    check(len(result['levels'])==2 and all(v['log_shear_change']==.005 for v in result['levels']),'only declared smaller-radius refinements')
    levels=[coarse_trial['levels'][0]]+result['levels']
    check([v['steps'] for v in levels]==[256,512,1024],'all original resolutions with coarse data reused')
    result['levels']=levels
    result['reused_verified_pairs']=256
    result['larger_radius_prediction_failure']=coarse_trial['prediction'][1]
    result['original_joint_trial_still_failed']=True
    derivative = LD(sensitivity['allocation_derivatives_per_initial_bank'][0][2])
    prediction = []
    for level in levels[:1]:
        delta = LD(level['log_shear_change'])
        actual = (LD(level['allocation']['PE_gain_J'])-LD(baseline['levels'][0]['allocation']['PE_gain_J']))/bank
        predicted = derivative*delta
        remainder = abs(actual-predicted)
        prediction.append(dict(log_shear_change=float(delta),predicted_change_per_initial_bank=float(predicted),
            achieved_change_per_initial_bank=float(actual),absolute_remainder_per_initial_bank=float(remainder),
            error_fraction_of_predicted_change=float(remainder/abs(predicted)),direction_passes=bool(actual*predicted>0),
            finite_budget_passes=bool(remainder <= LD(primary['finite_trial_criteria']['maximum_prediction_error_fraction'])*abs(predicted))))
    order = coarse_trial['Taylor_order']
    temporal = []
    refined = levels
    for name in ('PE_gain_J','TKE_heat_J','BE_heat_J','remaining_TKE_J','physical_shear_J','KE_change_J'):
        d0,d1 = (abs(LD(refined[i+1]['allocation'][name])-LD(refined[i]['allocation'][name])) for i in (0,1))
        f0 = sum(LD(r['allocation']['independent_recovery_bound_J']) for r in refined[:2])
        f1 = sum(LD(r['allocation']['independent_recovery_bound_J']) for r in refined[1:])
        resolved = bool(d0>f0 and d1>f1)
        temporal_order = float(np.log2(d0/d1)) if resolved else None
        passed = bool(d1 <= LD('.01')*bank and f1 < LD('.001')*bank and (not resolved or temporal_order >= .8))
        temporal.append(dict(quantity=name,fine_difference_initial_bank_fraction=float(d1/bank),order_resolved=resolved,observed_order=temporal_order,passed=passed))
    effects = [(LD(level['allocation']['PE_gain_J'])-LD(base['allocation']['PE_gain_J']))/bank for level,base in zip(refined,baseline['levels'],strict=True)]
    numerical_effect_error = abs(effects[0]-effects[2])
    numerical_passes = bool(numerical_effect_error <= LD(primary['finite_trial_criteria']['maximum_numerical_error_fraction'])*abs(derivative*LD('.005')))
    useful = bool(all(p['direction_passes'] and p['finite_budget_passes'] for p in prediction) and order >= primary['finite_trial_criteria']['minimum_Taylor_order'] and all(t['passed'] for t in temporal) and numerical_passes)
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
        prediction=prediction,Taylor_order=order,original_temporal_source_gates=temporal,
        original_temporal_source_gates_pass=all(t['passed'] for t in temporal),
        numerical_effect_error_per_initial_bank=float(numerical_effect_error),numerical_effect_budget_passes=numerical_passes,
        smaller_radius_admitted=useful,finite_trial_criteria=primary['finite_trial_criteria'],
        scope='Follow-up refinement for the already-declared+0.005logshear trial only. Reuses verified256step data and adds512/1024steps. Original+0.01prediction failure and joint-trial failure remain unchanged. Same10%prediction/1%numerical-effect and original physical/temporal criteria; no new radius, fitting or global adoption.',
        decision='Read smaller_radius_admitted for the separately declared refinement decision. This never relabels the original+0.01or joint-trial failures. Further physical scope remains unresolved.')


try:
    run()
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds'] = time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2,default=lambda value:value.item())+'\n')
print(json.dumps({k:result.get(k) for k in ('status','physical_pairs_checked','smaller_radius_admitted','seconds','error')}),flush=True)
