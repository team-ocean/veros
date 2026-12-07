"""Independent full-state replay and cumulative physical-work transpose audit."""
from pathlib import Path
import ast
from collections import namedtuple
import hashlib
import json
import math
import operator
import time
import traceback
import numpy as np

B=Path(__file__).resolve().parent
SP=B/'native-background-compensated-reverse-saved-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-background-compensated-reverse-saved-v1.json'
assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,new_native_steps=0,AD_calls=0)


def ref(p):
    p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def check(okay,name):
    result['checks']+=1;assert bool(okay),name


def run():
    checked(SPEC['producer'])
    raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());checked(raw['producer'])
    proof=json.loads(checked(primary['observer_verification']).read_text())
    check(proof['full_compensated_observers_admitted'] and proof['candidate_segmented_reverse_admitted'],'independently verified finite-response admission')
    check(raw['status']=='measured' and raw['stage']=='complete' and raw['native_evaluations']==1 and raw['AD_calls']==1 and raw['control_VJP_calls']==1,'complete cumulative native two-segment measurement')
    check(all(c['passed'] for c in raw['checks']),'producer prerequisites passed')
    prior=json.loads(checked(primary['prior']).read_text());prior_guard=json.loads(checked(primary['prior_guard']).read_text())
    check(prior['status']=='failed' and 'Terminal cotangent structure differs from the carry' in prior['error'] and prior_guard['returncode']==1,'original cross-template failure retained')
    check(raw['coarse']==prior['coarse'] and raw['preflight']==prior['preflight'] and all(c['passed'] for c in prior['checks']),'complete coarse result and probes reused without mutation')
    transferred=read(raw['terminal_seed']);coarse_seed=read(prior['coarse']['gradient'])
    check(transferred.keys()==coarse_seed.keys() and all(np.array_equal(transferred[n],coarse_seed[n]) and transferred[n].dtype==coarse_seed[n].dtype for n in transferred),'every coarse floating cotangent transferred exactly')
    check(all(row in raw['forward_states'] for row in prior['forward_states']),'coarse original-forward evidence reused exactly')
    check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean native reverse guard')
    for n in ('policy','primitive','simulation_helper','carry_helper','checkpoint_source'):checked(primary[n])
    for item in primary['native_sources']:checked(item)
    forward=json.loads(checked(primary['forward_report']).read_text())
    for name in ('runtime','versions','native_extensions','cpu_affinity'):
        check(raw['provenance'][name]==forward['provenance'][name],'compatible native runtime '+name)
    check(raw['settings']==forward['settings'] and raw['prefix_settings']==forward['prefix_settings'],'same native scientific configuration')
    base=read(forward['baseline']['initial']);initial=read(raw['initial'])
    check(len(base)==150 and initial.keys()==base.keys() and all(np.array_equal(initial[n],base[n]) for n in base),'exact complete150field initial')
    check(len(raw['preflight'])==4 and [p['step'] for p in raw['preflight']]==[1,3,17,24],'four frozen recording probes')
    for item in raw['preflight']:
        a,b=read(item['endpoint']),read(forward['baseline']['states'][item['step']-1])
        check(a.keys()==b.keys() and all(np.array_equal(a[n],b[n]) for n in a),'exact full-carry recording probe')
    replay={p['step']:p for p in raw['forward_states']}
    check(len(replay)==37 and sorted(replay)==list(range(1,38)),'complete distinct original-forward steps')
    states=[]
    for step in range(1,38):
        a,b=read(replay[step]['endpoint']),read(forward['baseline']['states'][step-1])
        check(len(a)==150 and a.keys()==b.keys() and all(np.array_equal(a[n],b[n]) for n in a),'exact150field original-forward replay step'+str(step))
        states.append(b)
    floating={n for n,v in base.items() if np.issubdtype(v.dtype,np.floating)}
    for name,step in [('fine',16),('coarse',37)]:
        endpoint=read(raw[name]['endpoint']);target=states[step-1]
        check(endpoint.keys()==target.keys() and all(np.array_equal(endpoint[n],target[n]) for n in endpoint),'exact native segment boundary '+name)
        gradient=read(raw[name]['gradient'])
        check(gradient.keys()==floating and all(np.isfinite(v).all() and v.shape==base[n].shape for n,v in gradient.items()),'complete finite carry cotangent '+name)
    products=read(raw['products']);carry=read(raw['fine']['gradient'])
    composed=np.array([LD(primary['background_reference'])*np.sum(carry['research_background_energy'][...,j].astype(LD)*base['maskW'][...,j]) for j in range(3)],dtype=LD)
    settings=raw['settings'];rho=LD(settings['rho_0']);width=base['dzw'].astype(LD).copy();width[-1]/=2
    wv=base['area_t'][2:4,2:4,None].astype(LD)*width;scale=LD(primary['physical_work_scale_J'])
    target=[];baseline_work=LD(0)
    for index,product in enumerate(forward['streamed_products']):
        a=base;before=read(product['initial_tangent']);derivative=LD(0)
        for i,b in enumerate(states):
            after=read(product['steps'][i]['tangent']);ta,tb=int(a['tau']),int(b['tau'])
            dt=LD(raw['prefix_settings']['dt_mom'] if i<16 else settings['dt_mom'])
            mid=(a['Nsqr'][2:4,2:4,:3,ta].astype(LD)+b['Nsqr'][2:4,2:4,:3,tb].astype(LD))/2
            dm=(before['Nsqr'][2:4,2:4,:3,ta].astype(LD)+after['Nsqr'][2:4,2:4,:3,tb].astype(LD))/2
            derivative+=rho*dt*np.sum((after['kappaM'][2:4,2:4,:3].astype(LD)*mid+b['kappaM'][2:4,2:4,:3].astype(LD)*dm)*wv[...,:3])/scale
            if index==0:baseline_work+=rho*dt*np.sum(b['kappaM'][2:4,2:4,:3].astype(LD)*mid*wv[...,:3])/scale
            a=b;before=after
        target.append(derivative)
    target=np.array(target,dtype=LD);crit=primary['criteria']
    check(np.allclose(composed,products['gradient'],rtol=crit['transpose_rtol'],atol=crit['transpose_atol']),'analytic initial funding control pullback')
    check(np.allclose(composed,target,rtol=crit['transpose_rtol'],atol=crit['transpose_atol']),'complete cumulative physical-work native transpose')
    check(np.isclose(products['value'],baseline_work,rtol=1e-12,atol=1e-8),'independent full37step cumulative work value')
    checkpoint=checked(primary['checkpoint_source'])
    names={'_integer','_split','_materialize','_reverse','validate_schedule','BinomialSchedule'}
    nodes=[n for n in ast.parse(checkpoint.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    check(len(nodes)==len(names),'frozen checkpoint schedule dependency')
    scope=dict(math=math,operator=operator,CheckpointAction=namedtuple('CheckpointAction','kind index end storage',defaults=(None,None)))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(checkpoint),'exec'),scope)
    counts={}
    for name,count in [('fine',16),('coarse',21)]:
        expected=scope['validate_schedule'](scope['BinomialSchedule'](count,ram_checkpoints=4));stats=raw[name]['statistics']
        check(all(stats[n]==v for n,v in expected.items()),'frozen '+name+' checkpoint counts')
        check(stats['peak_ram_checkpoints']==4 and stats['disk_saves']==0 and stats['reverse_compiler_options']==primary['reverse']['compiler_options'],'checkpoint/compiler policy '+name)
        counts[name]=expected
    result.update(status='verified',cumulative_native_checkpoint_candidate_admitted=True,initial_control_gradient=composed.astype(float).tolist(),
        direct_forward_gradient=target.astype(float).tolist(),maximum_transpose_error=float(np.max(abs(composed-target))),
        maximum_control_pullback_error=float(np.max(abs(composed-products['gradient']))),
        cumulative_work_scaled=float(baseline_work),objective_scale_J=primary['physical_work_scale_J'],
        exact_original_forward_states=37,fields_per_state=150,checkpoint_counts=counts,
        independent_finite_response=primary['observer_verification'],boundary_seed_transfer_exact=True,coarse_result_reused=primary['prior'],
        decision='Admit the tested two-timestep37step native complete-carry cumulative physical-work adjoint against independently verified compensated finite responses. Ordinary-native Taylor failure remains failed; no matched-time/range/source/nonlinear/global adoption.',
        scope='Specific3initial-funding cumulative physical-work objective at(1,1,1),309.375s native V10linearEOS column. Two complete adjoints composed at step16; fourRAMslots per segment. No new37step final208feature random-seed transpose claim.',
        original_ordinary_native_Taylor_gate_cleared=False)


try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START)
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','cumulative_native_checkpoint_candidate_admitted','maximum_transpose_error','maximum_control_pullback_error','checkpoint_counts','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
