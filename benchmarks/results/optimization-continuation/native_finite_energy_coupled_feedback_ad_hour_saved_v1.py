"""Independent saved reconstruction of full-hour nonlinear tile sensitivities."""
import ast
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

ROOT=Path(__file__).resolve().parent
SP=ROOT/'native-finite-energy-coupled-feedback-ad-hour-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=ROOT/'native-finite-energy-coupled-feedback-ad-hour-saved-v1.json'
assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,physical_pairs_checked=0,new_model_steps=0,AD_calls=0,FD=[])


def ref(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as data:return {n:data[n] for n in data.files}


def check(value,name):
    result['checks']+=1;assert bool(value),name


def functions(item,names,scope):
    p=checked(item);nodes=[n for n in ast.walk(ast.parse(p.read_text())) if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen independent functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),scope)


def features(state):
    t=int(state['tau']);sl=(slice(2,4),slice(2,4),slice(None),t)
    nominal=state['kappaM'][2:4,2:4,:-1].astype(LD)/state['Prandtlnumber'][2:4,2:4,:-1].astype(LD)
    f=state['kappaH'][2:4,2:4,:-1].astype(LD)/nominal
    return np.concatenate((state['temp'][sl].astype(LD).ravel(),(state['salt'][sl].astype(LD)-35).ravel(),
                           (state['tke'][sl].astype(LD)/LD('1e-6')).ravel(),f.ravel())).astype(float)


def observer_product(state,tangent):
    t=int(state['tau']);sl=(slice(2,4),slice(2,4),slice(None),t)
    owned=(slice(2,4),slice(2,4),slice(None,-1))
    k,m,p=(state[n][owned].astype(LD) for n in ('kappaH','kappaM','Prandtlnumber'))
    dk,dm,dp=(tangent[n][owned].astype(LD) for n in ('kappaH','kappaM','Prandtlnumber'))
    # Differentiate k*p/m directly, independently of the native observer's division chain.
    df=dk*p/m+k*dp/m-k*p*dm/(m*m)
    return np.concatenate((tangent['temp'][sl].astype(LD).ravel(),tangent['salt'][sl].astype(LD).ravel(),
                           (tangent['tke'][sl].astype(LD)/LD('1e-6')).ravel(),df.ravel())).astype(float)


def dot(first,second):
    check(first.keys()==second.keys(),'complete floating carry contraction schema')
    return float(sum(np.sum(first[n].astype(LD)*second[n].astype(LD),dtype=LD) for n in first))


def run():
    parent=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(parent['specification']).read_text())
    checked(parent['producer']);check(parent['producer']==primary['producer'],'frozen producer identity')
    check(parent['status']=='measured' and parent['stage']=='complete','complete full-hour response')
    check(parent['canonical_steps']==256 and parent['timestep_JVP_products']==512 and parent['checkpoint_sweeps']==2
          and parent['ordinary_FD_steps']==2048 and parent['ordinary_FD_responses']==8
          and parent['control_JVP_products']==parent['terminal_JVP_products']==parent['control_VJP_products']==2,'exact full-hour calls')
    guard=json.loads(checked(SPEC['parent_guard']).read_text())
    check('status' not in guard and 'stop_reason' not in guard and guard['resource_budget']['seconds']<=primary['budget']['timeout_seconds'],'clean resource guard')
    for item in primary['native_sources']:checked(item)
    for name in ('policy','simulation_helper','physical_helper','response_helper'):checked(primary[name])
    preflight_proof=json.loads(checked(primary['preflight_verification']).read_text())
    check(preflight_proof['status']=='verified','independent one-step product prerequisite')
    preflight=json.loads(checked(preflight_proof['parent']).read_text())
    physics_proof=json.loads(checked(primary['physics_verification']).read_text())
    check(physics_proof['status']=='verified' and physics_proof['temporal_gates']['passed'],'independent temporal physics prerequisite')
    physics_parent=json.loads(checked(physics_proof['parent']).read_text());level=physics_parent['levels'][0]
    rows=[json.loads(line) for line in checked(level['journal']).read_text().splitlines()]
    initial=read(parent['initial']);reference_initial=read(level['initial'])
    check(initial.keys()==reference_initial.keys() and len(initial)==145 and all(np.array_equal(initial[n],reference_initial[n]) for n in initial),'all145zero-control initial fields')
    check(parent['settings']==level['settings'],'exact physical settings')
    check(all(parent['provenance'][k]==level['provenance'][k] for k in ('runtime','versions','native_extensions','cpu_affinity')),'exact physical runtime')
    for name,digest in level['provenance']['source_sha256'].items():check(ref(ROOT.parents[2]/name)['sha256']==digest,'source '+name)
    final=read(parent['canonical_endpoint']);reference_final=read(level['final'])
    check(final.keys()==reference_final.keys() and all(np.array_equal(final[n],reference_final[n]) for n in final),'all145canonical endpoint fields')
    products=read(parent['native_products']);baseline=features(final)
    check(np.allclose(baseline,products['baseline'],rtol=1e-12,atol=1e-11),'independent physical terminal features')
    check(np.array_equal(products['seed'],np.cos(np.arange(60)+.5)/np.linalg.norm(np.cos(np.arange(60)+.5))),'original full output seed')
    seed=products['seed'];directions=[read(item) for item in parent['initial_directions']]
    hourly_jacobians=[]
    for index,row in enumerate(parent['baseline_tangents']):
        check(row['step']==index+1,'ordered saved full-state tangents')
        saved=read(row['arrays']);state=read(rows[index]['endpoint']);columns=[]
        for control in range(2):
            tangent={n.split('__',1)[1]:v for n,v in saved.items() if n.startswith(f'c{control}__')}
            check(all(np.isfinite(value).all() for value in tangent.values()),'finite complete direction')
            columns.append(observer_product(state,tangent))
        hourly_jacobians.append(np.stack(columns,axis=1))
    check(len(hourly_jacobians)==256,'all256saved observer products')
    jacobian=hourly_jacobians[-1]
    check(np.allclose(jacobian,products['jacobian'],rtol=1e-5,atol=1e-9),'independent terminal observer differentiation')
    reverse_summaries=[]
    for count,key in ((1,'firststep_reverse'),(256,'hour_reverse')):
        reverse=parent[key];gradient=read(reverse['carry_gradient']);endpoint=read(reverse['endpoint'])
        expected=read(rows[count-1]['endpoint'])
        check(endpoint.keys()==expected.keys() and all(np.array_equal(endpoint[n],expected[n]) for n in endpoint),'all145checkpoint endpoint fields')
        check(all(np.isfinite(value).all() for value in gradient.values()),'all complete initial cotangents finite')
        contractions=np.array([dot(gradient,direction) for direction in directions])
        target=seed@hourly_jacobians[count-1]
        check(np.allclose(contractions,reverse['gradient'],rtol=1e-5,atol=1e-9) and np.allclose(contractions,target,rtol=1e-5,atol=1e-9),'independent complete carry adjoint contraction')
        check(np.isclose(reverse['value'],seed@features(endpoint),rtol=1e-10,atol=1e-9),'independent checkpoint scalar')
        stats=reverse['statistics'];expected_stats=primary['checkpoint_counts'][str(count)]
        check(all(stats[n]==v for n,v in expected_stats.items()) and stats['peak_ram_checkpoints']<=16,'correct schedule including reverse primals')
        check(stats['reverse_compiler_options']=={'xla_backend_optimization_level':0},'scoped reverse compilation workaround')
        reverse_summaries.append(dict(steps=count,gradient=reverse['gradient'],independent_contractions=contractions.tolist(),forward_seed_product=target.tolist(),statistics=stats))
    solver_proof=json.loads(checked(primary['solver_verification']).read_text());solver=dict(np=np,LD=LD)
    functions(solver_proof['producer'],{'matrix','solve'},solver)
    oracle=dict(np=np,LD=LD,check=check);functions(primary['physical_helper'],{'audit'},oracle)
    bounds=((0,16),(16,32),(32,48),(48,60));first_intermediate_failure=None
    for sample in parent['FD']:
        pairs=[]
        for response in sample['responses']:
            trajectory=[json.loads(line) for line in checked(response['journal']).read_text().splitlines()]
            check(len(trajectory)==256,'complete ordinary FD journal')
            a=read(response['initial']);last=response['initial'];observations=[]
            check(a.keys()==initial.keys() and all(np.isfinite(v).all() for v in a.values()),'complete finite controlled initial state')
            for name in ('dzt','dzw','zt','zw','area_t','maskT','maskU','maskV','maskW','kbot'):
                check(np.array_equal(a[name],initial[name]),'fixed controlled geometry '+name)
            for index,row in enumerate(trajectory):
                check(row['step']==index+1 and row['input']==last,'exact ordinary FD chain')
                b=read(row['endpoint'])
                check(a.keys()==b.keys() and all(a[n].shape==b[n].shape and np.isfinite(b[n]).all() for n in a),'full finite native carry')
                check(float(b['time'])==(index+1)*14.0625 and int(b['itt'])==index+1 and int(b['tau'])==int(a['taup1'])
                      and int(b['taum1'])==int(a['tau']) and int(b['carry_failure_code'])==0,'clocks/slots/status')
                physical=oracle['audit'](a,b,parent['settings'],LD(primary['PE_recovery_bound_J']),solver)
                for n,v in row['physical'].items():check(np.isclose(v,physical[n],rtol=1e-6,atol=1e-7),'independent FD physical '+n)
                observations.append(features(b));result['physical_pairs_checked']+=1
                last=row['endpoint'];a=b
            check(last==response['endpoint'],'exact ordinary FD terminal state')
            check(np.allclose(observations[-1],response['features'],rtol=1e-12,atol=1e-11),'independent FD terminal observer')
            pairs.append(np.stack(observations))
        epsilon=sample['epsilon'];control=sample['control']
        fd=(pairs[0]-pairs[1])/(2*epsilon);metrics=[]
        for index in range(256):
            errors=[float(np.linalg.norm(fd[index,a:b]-hourly_jacobians[index][a:b,control])) for a,b in bounds]
            norms=[float(np.linalg.norm(hourly_jacobians[index][a:b,control])) for a,b in bounds]
            passed=[e<=1e-8+.002*n for e,n in zip(errors,norms)]
            if not all(passed) and first_intermediate_failure is None:first_intermediate_failure=dict(step=index+1,control=control,epsilon=epsilon,errors=errors,norms=norms)
            metrics.append(dict(step=index+1,errors=errors,norms=norms,groups_pass=passed))
        check(all(metrics[-1]['groups_pass']) and metrics[-1]['groups_pass']==sample['groups_pass'],'unchanged full-hour finite group gate')
        result['FD'].append(dict(control=control,epsilon=epsilon,final=metrics[-1],daily=metrics))
    check(result['physical_pairs_checked']==2048,'all2048ordinary physical FDpairs')
    check(len(result['FD'])==4 and {(r['control'],r['epsilon']) for r in result['FD']}=={(i,e) for i in range(2) for e in (1e-3,3e-4)},'both original scales and controls')
    result.update(status='verified',producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],
                  complete_hour_derivative_gate_passes=True,reverse_checks=reverse_summaries,first_intermediate_group_failure=first_intermediate_failure,
                  canonical_replay_scope='All145initial/canonical/checkpoint endpoint fields verified from raw arrays. Per-step canonical replay is a frozen-source audited runtime monitor against the independently verified ordinary trajectory.',
                  scope='Two original log controls and60physical output features over256steps, dt14.0625s, amplified stable homogeneous linear-EOS tile. Intermediate FDgroup decisions are auxiliary diagnostics; original full-hour gates remain mandatory. No useful optimizer-step, shear, transport, nonlinearEOS, global uniqueness or production claim.',
                  decision='The complete-hour tangent/checkpoint-adjoint and both original finite scales pass independent physical/product reconstruction. Broader coupled-policy work sources and useful finite updates remain before adoption.')


try:
    run()
except Exception as error:
    result.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
result['seconds']=time.perf_counter()-START
OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result.get(k) for k in ('status','physical_pairs_checked','seconds','error')}),flush=True)
