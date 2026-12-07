"""Independent native zero-bank limit and positive-root parity verification."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

B = Path(__file__).resolve().parent
SP = B/'native-midpoint-zero-bank-saved-v1-specification.json'
SPEC = json.loads(SP.read_text())
OUT = B/'native-midpoint-zero-bank-saved-v1.json'
assert not OUT.exists()
START = time.perf_counter()
LD = np.longdouble
result = dict(status='running',checks=0,positive_pairs=0,exact_zero_pairs=0,
              retained_invalid_pairs=0,new_model_steps=0,AD_calls=0,cases=[])


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path']) == item,item['path']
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


def moments(loss,dt):
    generator = np.array([[-loss*dt,0,dt],[1,0,0],[0,0,0]],dtype=float)
    propagator = expm(generator)
    return propagator[0,0],propagator[1,0],propagator[0,2],propagator[1,2]


def run():
    parent = json.loads(checked(SPEC['parent']).read_text())
    primary = json.loads(checked(parent['specification']).read_text())
    checked(parent['producer'])
    check(parent['producer'] == primary['producer'],'frozen producer identity')
    check(parent['status'] == 'measured' and parent['stage'] == 'complete' and parent['native_steps'] == 7 and parent['AD_calls'] == 0,'complete seven-step experiment')
    guard = json.loads(checked(SPEC['parent_guard']).read_text())
    check('stop_reason' not in guard and 'status' not in guard and guard['resource_budget']['seconds'] <= primary['budget']['timeout_seconds'],'clean bounded native worker')
    for name in ('policy_v2','policy_v3','primitive','simulation_helper','carry_helper','physical_helper','column_audit'):checked(primary[name])
    for item in primary['native_sources']:checked(item)
    baseline = json.loads(checked(primary['baseline']).read_text())
    baseline_proof = json.loads(checked(primary['baseline_verification']).read_text())
    check(baseline_proof['status'] == 'verified' and baseline_proof['parent'] == primary['baseline'],'compatible verified baseline')
    original = read(baseline['initial'])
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
    settings = baseline['settings']
    t = int(original['tau'])
    n = original['Nsqr'][2,2,:,t].astype(LD)
    a = LD(settings['c_k'])*np.sqrt(2/n)
    shear2 = sum((np.diff(original[v][2,2,:,t].astype(LD))/original['dzw'][:-1])**2 for v in ('u','v'))
    production = np.r_[a[:-1]*shear2,LD(0)]
    loss = LD(settings['c_eps'])*np.sqrt(n/2)+np.r_[a[:-1]*n[:-1],LD(0)]
    e_decay,phi,dt_phi,dt_psi = np.array([moments(l,primary['dt_seconds']) for l in loss]).T.astype(LD)
    gain = production*dt_psi
    check(np.all(gain < 1),'admissible fine-step infinitesimal mean root')
    mean_limit = phi/(1-gain)
    endpoint_limit = e_decay+dt_phi*production*mean_limit
    check(np.all(mean_limit > 0) and np.all(endpoint_limit > 0),'positive independent physical limit')
    coarse_gain = np.array([float(r)*moments(l,3600.)[3] for l,r in zip(loss,production)])
    critical = [float(brentq(lambda dt:float(r)*moments(l,dt)[3]-1.,primary['dt_seconds'],3600.)) if g > 1 else None for l,r,g in zip(loss,production,coarse_gain)]
    limits = []
    endpoints = {}
    for case in parent['cases']:
        version,epsilon = case['policy_version'],case['energy_scale']
        check(case['settings'] == settings and case['policy']['helper'] == primary[f'policy_v{version}'],'unchanged settings and declared policy')
        for k in ('runtime','versions','native_extensions','cpu_affinity'):check(case['provenance'][k] == baseline['provenance'][k],'matched runtime '+k)
        for name,digest in baseline['provenance']['source_sha256'].items():check(case['provenance']['source_sha256'][name] == digest,'unchanged native source '+name)
        initial,final = read(case['initial']),read(case['endpoint'])
        check(initial.keys() == final.keys() == original.keys() and len(initial) == 145,'complete145field carry')
        for name in initial:
            expected = original[name]*epsilon if name == 'tke' else original[name]
            check(np.array_equal(initial[name],expected),'exact declared input '+name)
        nonfinite = [name for name in final if not np.isfinite(final[name]).all()]
        check(nonfinite == case['nonfinite_fields'],'nonfinite report independently reconstructed')
        if version == 2 and epsilon == 0:
            check(bool(nonfinite) and 'kappaM' in nonfinite and 'tke' in nonfinite,'normalized-root zero failure retained')
            result['retained_invalid_pairs'] += 1
            continue
        check(not nonfinite and case['status_error'] is None,'finite native endpoint')
        check(float(final['time']-initial['time']) == primary['dt_seconds'] and int(final['itt']) == int(initial['itt'])+1,'exact clocks')
        check(int(final['tau']) == int(initial['taup1']) and int(final['taum1']) == int(initial['tau']) and int(final['taup1']) == int(initial['taum1']),'history rotation')
        check(int(final['carry_failure_code']) == 0 and int(final['carry_failed_iteration']) == -1,'valid native flags')
        check(all(np.array_equal(final[k],initial[k]) for k in initial if k.startswith('diagnostic_')),'disabled diagnostics unchanged')
        endpoints[version,epsilon] = final
        if epsilon > 0:
            physical = oracle['audit_native'](initial,final,settings,final['K_diss_v'],solver,solver['shear_source'],column,constants,LD(primary['PE_recovery_bound_J']))
            for k,v in physical.items():check(np.isclose(v,case['physical'][k],rtol=1e-6,atol=1e-7),'independent positive physical monitor '+k)
            result['positive_pairs'] += 1
            result['cases'].append(dict(label=case['label'],physical=physical))
            if epsilon < 1:
                tau = int(final['tau'])
                errors = []
                for x in range(2,4):
                    for y in range(2,4):
                        old = initial['tke'][x,y,:,t].astype(LD)
                        mid_n = (initial['Nsqr'][x,y,:,t].astype(LD)+final['Nsqr'][x,y,:,tau].astype(LD))/2
                        mean = final['tke_diss'][x,y].astype(LD)/(LD(settings['c_eps'])*np.sqrt(mid_n/2))
                        errors.extend([np.max(abs(mean/old-mean_limit)),np.max(abs(final['tke'][x,y,:,tau].astype(LD)/old-endpoint_limit)),np.max(abs(final['kappaM'][x,y,:-1].astype(LD)/(a[:-1]*old[:-1])-mean_limit[:-1]))])
                limits.append(dict(policy_version=version,energy_scale=epsilon,maximum_absolute_ratio_error=float(max(errors))))
        else:
            tau = int(final['tau'])
            check(all(np.array_equal(initial[k][...,t],final[k][...,tau]) for k in ('temp','salt','u','v','tke','Nsqr')),'exact absorbing physical state')
            check(all(np.all(final[k] == 0) for k in ('kappaM','kappaH','K_diss_v','P_diss_v','tke_diss','tke_surf_corr','P_diss_nonlin')),'exact zero transfer and coefficient identities')
            check(all(np.array_equal(initial[k],final[k]) for k in ('dzt','dzw','zt','zw','area_t','area_u','area_v','maskT','maskU','maskV','maskW','kbot','ht')),'fixed zero-bank geometry')
            m = solver['matrix'](np.zeros(4,dtype=LD),original['dzt'],original['dzw'],LD(primary['dt_seconds'])/2)
            check(np.array_equal(m,np.eye(4,dtype=LD)),'independent zero-flux dense operator')
            check(all(np.array_equal(solver['solve'](m,initial[k][2,2,:,t].astype(LD)),final[k][2,2,:,tau].astype(LD)) for k in ('temp','salt','u','v')),'independent zero CN identity')
            check(np.all(final['tke'][...,tau] == 0),'no spontaneous finite energy from zero')
            result['exact_zero_pairs'] += 1
    parity = []
    reference = json.loads(checked(primary['positive_endpoint_reference']).read_text())
    comparisons = [(endpoints[2,e],endpoints[3,e],f'V2/V3 epsilon{e}') for e in (1e-4,1e-6)]
    comparisons.append((read(reference['baseline_endpoint']),endpoints[3,1.], 'original positive-bank endpoint'))
    for left,right,label in comparisons:
        check(left.keys() == right.keys(),'complete parity schema')
        for name in left:
            if np.issubdtype(left[name].dtype,np.floating):check(np.allclose(left[name],right[name],rtol=1e-12,atol=1e-13),'full-carry parity '+label+' '+name)
            else:check(np.array_equal(left[name],right[name]),'exact discrete parity '+label+' '+name)
        parity.append(dict(label=label,fields=145,maximum_absolute_error=max(float(np.max(abs(left[k]-right[k]))) for k in left if np.issubdtype(left[k].dtype,np.floating))))
    for version in (2,3):
        large,small = [next(r['maximum_absolute_ratio_error'] for r in limits if r['policy_version'] == version and r['energy_scale'] == e) for e in (1e-4,1e-6)]
        check(small <= primary['boundary_criteria']['positive_side_limit_absolute_error'] and small < large,'declared strict-side limit and improvement')
    check(result['positive_pairs'] == 5 and result['exact_zero_pairs'] == result['retained_invalid_pairs'] == 1,'complete predeclared case coverage')
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
        fine_step_feedback_gain=gain.astype(float).tolist(),mean_energy_limit_factor=mean_limit.astype(float).tolist(),endpoint_energy_limit_factor=endpoint_limit.astype(float).tolist(),
        coarse_3600s_feedback_gain=coarse_gain.tolist(),critical_dt_seconds=critical,strict_side_limit_checks=limits,full_carry_parity=parity,
        decision='The fine-step zero-bank failure is removable normalization. The absolute-coefficient candidate preserves positive-bank physics and has an exact absorbing zero-energy state matching the admissible strict-side limit. Existing3600s feedback gains exceed1 at two interfaces, so no coarse or global boundary support follows.',
        scope='One14.0625sstep in the existing homogeneous stable uncapped linear-EOS fixture. No boundary JVP, full-carry differentiability, signed-deficit repair, transported bank, nonlinear-EOS or full-hour V3 support established.')


try:
    run()
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds'] = time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result.get(k) for k in ('status','checks','positive_pairs','exact_zero_pairs','seconds','error')}),flush=True)
