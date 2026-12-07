"""Independent ninety-digit finite-response audit of the binary64 primitives."""
from pathlib import Path
from decimal import Decimal as D, getcontext
import ast
import decimal
import hashlib
import json
import time
import traceback
import numpy as np

B = Path(__file__).resolve().parent
SP = B / 'native-background-compensated-primitives-saved-v2-specification.json'
SPEC = json.loads(SP.read_text())
OUT = B / 'native-background-compensated-primitives-saved-v2.json'
assert not OUT.exists()
getcontext().prec = 90
START = time.perf_counter()
result = dict(status='running', checks=0, new_native_steps=0, AD_calls=0)


def ref(p):
    p = Path(p)
    return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path']) == item
    return Path(item['path'])


def dec(v):
    return D.from_float(float(v))


def read(item):
    with np.load(checked(item), allow_pickle=False) as z:
        return {n: z[n] for n in z.files}


def check(okay, name):
    result['checks'] += 1
    assert bool(okay), name


def run():
    checked(SPEC['producer'])
    parent = json.loads(checked(SPEC['parent']).read_text())
    pspec = json.loads(checked(parent['specification']).read_text())
    original = json.loads(checked(pspec['reference']).read_text())
    ospec = json.loads(checked(original['specification']).read_text())
    source = checked(original['producer'])
    independent = json.loads(checked(pspec['reference_verification']).read_text())
    check(parent['status'] == 'measured' and len(parent['trials']) == 4, 'all primitive rays present')
    check(independent['conditional_local_reference_admitted'], 'independently validated reference')
    check(list(json.loads(checked(SPEC['parent_guard']).read_text())) == ['resource_budget'], 'clean primitive guard')
    scope = dict(D=D, ZERO=D(0), ONE=D(1), TWO=D(2), np=np)
    functions = [n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef)]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), scope)
    audit_source = checked(independent['producer'])
    function = next(n for n in ast.parse(audit_source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'augmented_moments')
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(audit_source), 'exec'), scope)
    scope['scope'] = scope
    scope['moments'] = scope['augmented_moments']
    a = read(ospec['initial'])
    raw = json.loads(checked(ospec['native_report']).read_text())
    settings = raw['prefix_settings']
    constants = {}
    for node in ast.parse(checked(ospec['eos']).read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            constants[node.targets[0].id] = eval(compile(ast.Expression(node.value), 'frozenEOS', 'eval'), {}, constants)
    t0 = int(a['tau'])
    scope.update(dt=dec(settings['dt_mom']), h=[dec(v) for v in a['dzt']],
        d=[dec(v) for v in a['dzw']], g=dec(settings['grav']), bt=dec(constants['betaT']),
        bs=dec(constants['betaS']), ck=dec(settings['c_k']), ce=dec(settings['c_eps']),
        alpha=dec(settings['alpha_tke']), background=dec(2e-5),
        flux=dec(a['forc_temp_surface'][2, 2]),
        mass=dec(settings['rho_0'])*sum((dec(v) for v in a['area_t'][2:4,2:4].ravel()),D(0)))
    scope['width'] = scope['d'].copy(); scope['width'][-1] /= 2
    for target, name in [('T0','temp'),('S0','salt'),('U0','u'),('V0','v'),('E0','tke'),('N0','Nsqr')]:
        scope[target] = [dec(v) for v in a[name][2,2,:,t0]]
    bank = [dec(v) for v in a['research_background_energy'][2,2]]
    coefficients = parent['baseline_coefficients']
    x = [dec(v) for v in coefficients['kappa']] + [dec(coefficients['fraction'])]
    scope['scales'] = x[:4]
    _, base = scope['evaluate'](x, bank)
    field_map = dict(delta_temp='temp',delta_salt='salt',delta_u='u',delta_v='v',
        delta_Nsqr='Nsqr',delta_mid='mid',delta_energy='energy',delta_mean='mean',delta_production='production')
    rows=[]
    for trial in parent['trials']:
        dx = [dec(v) for v in trial['delta_kappa']] + [dec(trial['delta_fraction'])]
        _, value = scope['evaluate']([b+d for b,d in zip(x,dx,strict=True)], bank)
        change = value['physical_work_J'] - base['physical_work_J']
        error = dec(trial['response']['physical_work_change_J']) - change
        curvature = D(next(t['remainder_J_decimal'] for t in original['reference_trials']
            if t['family']=='ideal' and t['epsilon']==trial['epsilon'] and t['sign']==trial['sign']))
        ratio = abs(error)/curvature
        check(ratio < D('.01'), 'original-radius finite work error below1percent curvature')
        fields=[]
        for name, reference_name in field_map.items():
            exact = [p-b for p,b in zip(value[reference_name],base[reference_name],strict=True)]
            errors = [abs(dec(p)-e) for p,e in zip(trial['response'][name],exact,strict=True)]
            scale = max((abs(v) for v in exact),default=D(0))
            if scale:
                relative = max(errors)/scale
                check(relative < D('2e-13'), 'finite field response '+name)
            else:
                relative = D(0)
                check(max(errors)==0, 'exact zero field response '+name)
            fields.append(dict(field=name,maximum_absolute_error_decimal=str(max(errors)),relative_error=float(relative)))
        inventory=sum(((p-b)*h for p,b,h in zip(value['temp'],base['temp'],scope['h'],strict=True)),D(0))
        check(abs(inventory)<D('1e-80'), 'independent finite tracer inventory')
        # Fixed rounded native coefficients are not an exact coupled root.
        # Include their explicit kappa - a*mean defect in the physical identity.
        corrected=[]
        for coefficients, state in [(x,base),([b+d for b,d in zip(x,dx,strict=True)],value)]:
            dt=scope['dt'];width=scope['width']
            transport=[D(0)]*4
            for i in range(3):
                c=scope['alpha']*(coefficients[i]+coefficients[i+1])/(D(2)*scope['h'][i+1])
                flux=c*(state['mean'][i+1]-state['mean'][i])
                transport[i]+=dt*flux/width[i]
                transport[i+1]-=dt*flux/width[i+1]
            budget=[]
            for i in range(4):
                n=state['mid'][i];rate=scope['ck']*(D(2)/n).sqrt();gamma=scope['ce']*(n/D(2)).sqrt()
                physical=dt*rate*state['mean'][i]*n if i<3 else D(0)
                budget.append(scope['E0'][i]+dt*state['production'][i]+transport[i]-state['energy'][i]-physical-dt*gamma*state['mean'][i])
            corrected.append(max(abs(v) for v in budget))
        check(max(corrected)<D('1e-75'), 'independent frozen moment physical budgets including coefficient closure defect')
        rows.append(dict(epsilon=trial['epsilon'],sign=trial['sign'],reference_change_J_decimal=str(change),
            primitive_response_error_J_decimal=str(error),resolved_curvature_J_decimal=str(curvature),
            error_to_curvature_ratio=float(ratio),fields=fields))
    result.update(status='verified',compensated_primitives_admitted=True,trials=rows,
        maximum_response_error_J=max(abs(float(r['primitive_response_error_J_decimal'])) for r in rows),
        maximum_error_to_curvature_ratio=max(r['error_to_curvature_ratio'] for r in rows),
        independent_precision=90,reference_evaluations=5,reference_roots=0,
        decision='Fixed-native-baseline binary64 finite responses resolve original-radius work changes below1percent of verified curvature. Admit coupled increment-root prototype; no full-window/native Taylor promotion.',
        scope='Independent90digit direct augmented-series energy moments; frozen CN/EOS structure shared with previously verified reference. Conditional fixed physical input and supplied coefficient changes only.',
        original_full37step_native_Taylor_gate_cleared=False)


try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START)
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','compensated_primitives_admitted','maximum_response_error_J','maximum_error_to_curvature_ratio','seconds','error')}))
if result['status']!='verified':
    raise SystemExit(1)
