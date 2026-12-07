"""Independent physical right-derivative oracle at zero incoming TKE."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.linalg import expm

B = Path(__file__).resolve().parent
SP = B/'native-midpoint-boundary-products-saved-v1-specification.json'
SPEC = json.loads(SP.read_text())
OUT = B/'native-midpoint-boundary-products-saved-v1.json'
assert not OUT.exists()
START = time.perf_counter()
LD = np.longdouble
result = dict(status='running',checks=0,physical_FD_pairs=0,new_model_steps=0,AD_calls=0,FD=[])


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


def flux_derivative(coefficient,field,h,d,dt):
    flux = coefficient*np.diff(field)/d[:-1]
    value = np.zeros(4,dtype=LD)
    value[:-1] += flux/h[:-1]
    value[1:] -= flux/h[1:]
    return dt*value


def observe(state,energy,coefficient,dt):
    t = int(state['tau'])
    r = (slice(2,4),slice(2,4))
    sl = (*r,slice(None),t)
    return np.concatenate((state['temp'][sl].astype(LD).ravel(),(state['salt'][sl].astype(LD)-35).ravel(),
        (state['tke'][sl].astype(LD)/LD('1e-6')).ravel(),(state['kappaH'][r][...,:-1].astype(LD)/coefficient[...,:-1]).ravel(),
        state['u'][sl].astype(LD).ravel(),state['v'][sl].astype(LD).ravel(),
        (dt*state['K_diss_v'][r].astype(LD)/energy).ravel(),(dt*state['P_diss_v'][r].astype(LD)/energy).ravel(),
        (dt*state['tke_diss'][r].astype(LD)/energy).ravel()))


def run():
    parent = json.loads(checked(SPEC['parent']).read_text())
    primary = json.loads(checked(parent['specification']).read_text())
    checked(parent['producer'])
    check(parent['producer'] == primary['producer'] and parent['status'] == 'measured' and parent['stage'] == 'complete' and parent['evaluations'] == 5 and parent['AD_calls'] == 2,'complete bounded native products')
    guard = json.loads(checked(SPEC['parent_guard']).read_text())
    check('stop_reason' not in guard and 'status' not in guard,'clean native guard')
    for n in ('policy','primitive','simulation_helper','carry_helper','physical_helper','column_audit'):checked(primary[n])
    for item in primary['native_sources']:checked(item)
    boundary = json.loads(checked(primary['boundary_verification']).read_text())
    check(boundary['status'] == 'verified','verified physical boundary limit')
    boundary_raw = json.loads(checked(boundary['parent']).read_text())
    zero = next(c for c in boundary_raw['cases'] if c['policy_version'] == 3 and c['energy_scale'] == 0)
    positive = next(c for c in boundary_raw['cases'] if c['policy_version'] == 3 and c['energy_scale'] == 1)
    original = read(positive['initial'])
    initial,final = read(parent['initial']),read(parent['endpoint'])
    for item,values in ((zero['initial'],initial),(zero['endpoint'],final)):
        old = read(item)
        check(old.keys() == values.keys() and len(values) == 145 and all(np.array_equal(old[n],values[n]) for n in old),'exact145field verified zero replay')
    settings = parent['settings']
    check(settings == zero['settings'],'same physical settings')
    for k in ('runtime','versions','native_extensions','cpu_affinity'):check(parent['provenance'][k] == zero['provenance'][k],'same runtime '+k)
    for name,digest in zero['provenance']['source_sha256'].items():check(parent['provenance']['source_sha256'][name] == digest,'same source '+name)
    dt = LD(primary['dt_seconds'])
    t = int(original['tau'])
    energy = original['tke'][2:4,2:4,:,t].astype(LD)
    n = original['Nsqr'][2:4,2:4,:,t].astype(LD)
    a = LD(settings['c_k'])*np.sqrt(2/n)
    gamma = LD(settings['c_eps'])*np.sqrt(n/2)
    coefficient_scale = a*energy
    normalization = read(parent['normalization'])
    check(np.allclose(normalization['energy'],energy,rtol=1e-15,atol=0) and np.allclose(normalization['coefficient'],coefficient_scale,rtol=1e-15,atol=0),'fixed positive reference normalization')
    h,d = original['dzt'].astype(LD),original['dzw'].astype(LD)
    derivatives = {k:np.zeros((2,2,4),dtype=LD) for k in ('temp','salt','u','v','tke','coefficient','source','work','heat')}
    for x in range(2):
        for y in range(2):
            local_a,local_n,local_e = a[x,y],n[x,y],energy[x,y]
            shear2 = sum((np.diff(original[k][x+2,y+2,:,t].astype(LD))/d[:-1])**2 for k in ('u','v'))
            production = np.r_[local_a[:-1]*shear2,LD(0)]
            loss = gamma[x,y]+np.r_[local_a[:-1]*local_n[:-1],LD(0)]
            means,endpoints = np.zeros(4,dtype=LD),np.zeros(4,dtype=LD)
            for z in range(4):
                propagator = expm(np.array([[-loss[z]*dt,0,dt],[1,0,0],[0,0,0]],dtype=float))
                gain = production[z]*LD(propagator[1,2])
                check(gain < 1,'admissible physical derivative root')
                means[z] = local_e[z]*LD(propagator[1,0])/(1-gain)
                endpoints[z] = local_e[z]*LD(propagator[0,0])+production[z]*means[z]*LD(propagator[0,2])
            dk = local_a*means
            for k in ('temp','salt','u','v'):
                derivatives[k][x,y] = flux_derivative(dk[:-1],original[k][x+2,y+2,:,t].astype(LD),h,d,dt)
            derivatives['tke'][x,y] = endpoints
            derivatives['coefficient'][x,y] = dk
            derivatives['source'][x,y] = production*means
            derivatives['work'][x,y] = np.r_[dk[:-1]*local_n[:-1],LD(0)]
            derivatives['heat'][x,y] = gamma[x,y]*means
    expected = np.concatenate((derivatives['temp'].ravel(),derivatives['salt'].ravel(),(derivatives['tke']/LD('1e-6')).ravel(),
        (derivatives['coefficient'][...,:-1]/coefficient_scale[...,:-1]).ravel(),derivatives['u'].ravel(),derivatives['v'].ravel(),
        (dt*derivatives['source']/energy).ravel(),(dt*derivatives['work']/energy).ravel(),(dt*derivatives['heat']/energy).ravel()))
    products = read(parent['products'])
    baseline = observe(final,energy,coefficient_scale,dt)
    check(np.allclose(baseline,products['baseline'],rtol=1e-10,atol=1e-9),'independent physical observer')
    check(expected.shape == (140,) and np.allclose(products['tangent'],expected,rtol=1e-10,atol=1e-10),'independent closed-form physical right derivative')
    contraction = np.sum(products['seed'].astype(LD)*expected,dtype=LD)
    check(np.allclose(products['gradient'],contraction,rtol=1e-5,atol=1e-9),'independent physical cotangent contraction')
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
    groups = [(0,16),(16,32),(32,48),(48,60),(60,76),(76,92),(92,108),(108,124),(124,140)]
    for epsilon,row in zip(primary['one_sided_scales'],parent['FD'],strict=True):
        check(row['epsilon'] == epsilon,'original numerical scales for separately specified boundary family')
        before,after = read(row['initial']),read(row['endpoint'])
        check(before.keys() == original.keys() and len(before) == 145,'complete physical input')
        for k in before:check(np.array_equal(before[k],original[k]*epsilon if k == 'tke' else original[k]),'exact one-sided input '+k)
        physical = oracle['audit_native'](before,after,settings,after['K_diss_v'],solver,solver['shear_source'],column,constants,LD(primary['PE_recovery_bound_J']))
        result['physical_FD_pairs'] += 1
        observed = observe(after,energy,coefficient_scale,dt)
        check(np.allclose(observed,read(row['features'])['values'],rtol=1e-10,atol=1e-9),'independent perturbed physical features')
        fd = (observed-baseline)/LD(epsilon)
        errors = [float(np.linalg.norm(fd[a:b]-expected[a:b])) for a,b in groups]
        norms = [float(np.linalg.norm(expected[a:b])) for a,b in groups]
        passes = [error <= 1e-8+.002*norm for error,norm in zip(errors,norms)]
        check(all(passes) and all(row['groups_pass']),'original numerical group budgets independently pass')
        result['FD'].append(dict(epsilon=epsilon,errors=errors,norms=norms,groups_pass=passes,physical=physical))
    width = d.copy()
    width[-1] /= 2
    weight = LD(settings['rho_0'])*original['area_t'][2:4,2:4,None].astype(LD)*width
    bank = np.sum(energy*weight)
    allocation = dict(initial_TKE=1.,physical_shear=float(dt*np.sum(derivatives['source']*weight)/bank),PE_work=float(dt*np.sum(derivatives['work']*weight)/bank),TKE_heat=float(dt*np.sum(derivatives['heat']*weight)/bank),remaining_TKE=float(np.sum(derivatives['tke']*weight)/bank))
    check(abs(allocation['initial_TKE']+allocation['physical_shear']-allocation['PE_work']-allocation['TKE_heat']-allocation['remaining_TKE']) <= 500*np.finfo(float).eps,'independent derivative energy identity')
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
        physical_features=140,one_sided_group_checks=18,maximum_absolute_analytic_JVP_error=float(np.max(abs(products['tangent'].astype(LD)-expected))),
        transpose_absolute_error=float(abs(LD(products['gradient'][0])-contraction)),allocation_derivatives_per_original_bank=allocation,
        scope='One14.0625s native V3step, one nonnegative initial-energy amplitude and140physical features with fixed positive-reference coefficient normalization. Original numerical budgets retained. This is a physical right derivative, not a full-carry Frechet derivative of square-root diagnostics. No signed deficit, transported-bank, nonlinear-EOS or V3full-hour claim.',
        decision='Native physical zero-bank right derivative and cotangent contraction agree with independent scalar moments/dense-CN limit and both ordinary one-sided scales. The next unresolved physical coupling is conservative native TKE transport into an initially empty bank.')


try:
    run()
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds'] = time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result.get(k) for k in ('status','checks','physical_FD_pairs','seconds','error')}),flush=True)
