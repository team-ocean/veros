"""Independent physical and finite-effect reconstruction of shear trials."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parent
SP = ROOT/'native-midpoint-finite-shear-saved-v1-specification.json'
SPEC = json.loads(SP.read_text())
OUT = ROOT/'native-midpoint-finite-shear-saved-v1.json'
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
    check(parent['status'] == 'measured' and parent['stage'] == 'complete' and parent['new_native_steps'] == 2048 and parent['AD_calls'] == 0,'complete ordinary trials')
    guard = json.loads(checked(SPEC['parent_guard']).read_text())
    check('stop_reason' not in guard and 'status' not in guard and guard['resource_budget']['seconds'] <= primary['budget']['timeout_seconds'],'clean resource guard')
    for item in primary['native_sources']: checked(item)
    for n in ('policy','primitive','simulation_helper','carry_helper','physical_helper','column_audit'): checked(primary[n])
    baseline = json.loads(checked(primary['baseline_verification']).read_text())
    sensitivity = json.loads(checked(primary['sensitivity_verification']).read_text())
    check(baseline['status'] == sensitivity['status'] == 'verified' and sensitivity['complete_hour_derivative_gate_passes'],'verified baseline and derivative')
    base_parent = json.loads(checked(baseline['parent']).read_text())
    original = read(base_parent['levels'][0]['initial'])
    oracle = dict(np=np,LD=LD,check=check,checked=checked,expm=expm,ast=ast)
    functions(primary['physical_helper'],{'column_oracle','audit_native'},oracle)
    column = oracle['column_oracle'](primary['column_audit'])
    solver_proof = json.loads(checked(primary['solver_verification']).read_text())
    solver = dict(np=np,LD=LD)
    functions(solver_proof['producer'],{'matrix','solve','shear_source'},solver)
    constants = {}
    eos = next(i for i in primary['native_sources'] if i['path'].endswith('/density/linear_eq.py'))
    for node in ast.parse(checked(eos).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            constants[node.targets[0].id] = eval(compile(ast.Expression(node.value),eos['path'],'eval'),{},constants)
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
            physical = oracle['audit_native'](a,b,settings,b['K_diss_v'],solver,solver['shear_source'],column,constants,LD(primary['PE_recovery_bound_J']))
            for n,v in physical.items(): check(np.isclose(v,row['physical'][n],rtol=1e-6,atol=1e-7),'independent physical monitor '+n)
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
    check(result['physical_pairs_checked'] == 2048,'all native pairs independently checked')
    levels = result['levels']
    derivative = LD(sensitivity['allocation_derivatives_per_initial_bank'][0][2])
    prediction = []
    for level in levels[:2]:
        delta = LD(level['log_shear_change'])
        actual = (LD(level['allocation']['PE_gain_J'])-LD(baseline['levels'][0]['allocation']['PE_gain_J']))/bank
        predicted = derivative*delta
        remainder = abs(actual-predicted)
        prediction.append(dict(log_shear_change=float(delta),predicted_change_per_initial_bank=float(predicted),
            achieved_change_per_initial_bank=float(actual),absolute_remainder_per_initial_bank=float(remainder),
            error_fraction_of_predicted_change=float(remainder/abs(predicted)),direction_passes=bool(actual*predicted>0),
            finite_budget_passes=bool(remainder <= LD(primary['finite_trial_criteria']['maximum_prediction_error_fraction'])*abs(predicted))))
    order = float(np.log2(LD(prediction[1]['absolute_remainder_per_initial_bank'])/LD(prediction[0]['absolute_remainder_per_initial_bank'])))
    temporal = []
    refined = levels[1:]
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
    numerical_passes = bool(numerical_effect_error <= LD(primary['finite_trial_criteria']['maximum_numerical_error_fraction'])*abs(derivative*LD('.01')))
    useful = bool(all(p['direction_passes'] and p['finite_budget_passes'] for p in prediction) and order >= primary['finite_trial_criteria']['minimum_Taylor_order'] and all(t['passed'] for t in temporal) and numerical_passes)
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
        prediction=prediction,Taylor_order=order,original_temporal_source_gates=temporal,
        original_temporal_source_gates_pass=all(t['passed'] for t in temporal),
        numerical_effect_error_per_initial_bank=float(numerical_effect_error),numerical_effect_budget_passes=numerical_passes,
        finite_trial_passes=useful,finite_trial_criteria=primary['finite_trial_criteria'],
        scope='Separate finite initial-shear trial in the homogeneous stable uncapped positive-bank midpoint hour. Original derivative and temporal criteria unchanged. The new 10% finite-effect budget applies only to this stated trial; no optimizer fit, uncertainty scale, global or physical adoption is established.',
        decision='Read finite_trial_passes for the separately declared useful finite-change prediction decision. A verified negative outcome preserves the failed trial; further physics scope remains unresolved.')


try:
    run()
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds'] = time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result.get(k) for k in ('status','physical_pairs_checked','finite_trial_passes','seconds','error')}),flush=True)
