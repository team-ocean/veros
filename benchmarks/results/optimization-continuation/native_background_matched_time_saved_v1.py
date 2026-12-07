"""Independent native physics and ninety-digit matched-time response audit."""
from pathlib import Path
from decimal import Decimal as D,getcontext
import ast
import copy
import hashlib
import json
import time
import traceback
import numpy as np
from scipy.optimize import brentq
from native_wbank_spectral_audit_v1 import spectral_reference

B=Path(__file__).resolve().parent
SP=B/'native-background-matched-time-saved-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-background-matched-time-saved-v1.json';assert not OUT.exists()
START=time.perf_counter();getcontext().prec=90
ZERO=D(0);ONE=D(1);TWO=D(2);LD=np.longdouble
result=dict(status='running',stage='source',checks=0,native_physical_pairs=0,reference_roots=0,reference_evaluations=0,new_native_steps=0,AD_calls=0,steps=[])


def ref(p):
    p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def dec(v):
    return D.from_float(float(v))


def check(okay,name):
    result['checks']+=1;assert bool(okay),name


def save():
    result['seconds']=time.perf_counter()-START;OUT.write_text(json.dumps(result,indent=2)+'\n')


def prepare(source,spec,cut_kind,return_expression,scope):
    nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef)]
    setup=copy.deepcopy(next(n for n in nodes if n.name=='run'))
    if cut_kind=='baseline':
        cut=next(i for i,n in enumerate(setup.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='base' for t in n.targets))
    else:
        cut=next(i for i,n in enumerate(setup.body) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='trial')
    setup.name='prepare';setup.body=setup.body[:cut]+ast.parse('return '+return_expression).body
    scope.update(SPEC=spec,result=dict(checks=0))
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes+[setup],type_ignores=[])),str(source),'exec'),scope)
    return scope['prepare']()


def weighted(values,width,mass):
    return mass*sum((v*w for v,w in zip(values,width,strict=True)),ZERO)


def run():
    checked(SPEC['producer'])
    raw=json.loads(checked(SPEC['native_report']).read_text());primary=json.loads(checked(raw['specification']).read_text())
    response=json.loads(checked(SPEC['response']).read_text())
    check(raw['status']=='measured' and raw['ordinary_steps']==74 and raw['AD_calls']==74 and raw['native_evaluations']==148,'complete native finer stream')
    check(response['status']=='measured' and len(response['steps'])==74,'complete finer useful response')
    check(all(c['passed'] for c in raw['checks']),'native producer checks')
    for item in (SPEC['native_guard'],SPEC['response_guard']):check(list(json.loads(checked(item).read_text()))==['resource_budget'],'clean upstream resource guard')
    for name in ('policy','primitive','simulation_helper','carry_helper'):checked(primary[name])
    for item in primary['native_sources']:checked(item)
    original=json.loads(checked(primary['coarse_report']).read_text());base=read(raw['baseline']['initial']);coarse_base=read(original['baseline']['initial']);useful=read(raw['useful_initial'])
    check(len(base)==150 and base.keys()==coarse_base.keys() and all(np.array_equal(base[n],coarse_base[n]) for n in base),'identical complete scientific initial state')
    check(all(np.array_equal(useful[n],base[n]) for n in base if n!='research_background_energy'),'only useful initial funding changes')
    for name in ('runtime','versions','native_extensions','cpu_affinity'):check(raw['provenance'][name]==original['provenance'][name],'same runtime '+name)
    for phase,name in [('settings','coarse'),('prefix_settings','prefix')]:
        expected=dict(original[phase]);dt=expected['dt_mom']/2;expected.update(dt_mom=dt,dt_tracer=dt,runlen=dt)
        check(raw[phase]==expected,'only '+name+' timestep halved')
    states=[read(v) for v in raw['baseline']['states']]
    # Reuse the frozen independent native audit setup, not its old trajectory loop.
    native_proof=json.loads(checked(SPEC['native_audit_reference']).read_text())
    audit_source=checked(native_proof['producer']);audit_spec=json.loads(checked(native_proof['specification']).read_text())
    physics_scope=dict(np=np,LD=LD,Path=Path,ast=ast,json=json,hashlib=hashlib,brentq=brentq,spectral_reference=spectral_reference)
    physics,solver,constants=prepare(audit_source,audit_spec,'baseline','(physics,solver,constants)',physics_scope)
    baseline_metrics=[];a=base
    for i,b in enumerate(states):
        active=raw['prefix_settings'] if i<32 else raw['settings'];factor=float(b['research_background_factor'][2,2])
        trial=dict(label='ample-candidate' if factor==1 else 'limited-candidate',background_pattern=a['research_background_energy'][2,2].tolist(),surface_temperature_flux=float(a['forc_temp_surface'][2,2]))
        metric=physics['audit_pair'](a,b,active,trial,primary['physical_criteria'],solver,constants)
        check(metric['active_background_interfaces']==([] if factor==1 else [2]*4),'native expected funding branch')
        baseline_metrics.append(metric);result['native_physical_pairs']+=1;a=b
    check(float(states[-1]['time'])==309.375 and int(states[-1]['itt'])==74,'matched native endpoint')
    # Distinct90digit augmented moments and absolute-root solve, reused without changes.
    coarse_proof=json.loads(checked(SPEC['coarse_reference_verification']).read_text());source=checked(coarse_proof['producer']);old_spec=json.loads(checked(coarse_proof['specification']).read_text())
    oracle=dict(np=np,D=D,ZERO=ZERO,ONE=ONE,TWO=TWO,Path=Path,ast=ast,json=json,hashlib=hashlib)
    prepare(source,old_spec,'trial','(anchors,raw,base,states,reference)',oracle)
    oracle['SPEC']=SPEC;oracle['result']=result
    scope=oracle['scope'];mass=scope['mass'];width=scope['width']
    anchors=[oracle['make_anchor'](base if i==0 else states[i-1],b,dec(raw['prefix_settings']['dt_mom'] if i<32 else raw['settings']['dt_mom'])) for i,b in enumerate(states)]
    initial=response['initial']
    incoming={n:[b+dec(d) for b,d in zip(anchors[0]['old'][n],initial[n],strict=True)] for n in anchors[0]['old']}
    work=ZERO;alloc=dict(source=ZERO,heat=ZERO,remaining=ZERO,work=ZERO,background_work=ZERO,remaining_background=ZERO)
    for i,anchor in enumerate(anchors):
        result['stage']='reference-useful-step-'+str(i+1)
        x,endpoint,value,error,iterations,correction=oracle['root'](incoming,anchor)
        saved=response['steps'][i];delta_work=value['physical_work_J']-anchor['base']['physical_work_J'];work+=delta_work
        fields=[]
        for name in endpoint:
            exact=[p-b for p,b in zip(endpoint[name],anchor['end'][name],strict=True)]
            errors=[abs(dec(n)-r) for n,r in zip(saved['delta'][name],exact,strict=True)]
            scale=max(abs(v) for v in exact);relative=max(errors)/scale if scale>D('1e-65') else ZERO
            check(relative<D('2e-12') if scale>D('1e-65') else max(errors)<D('1e-65'),'independent finer finite field '+name)
            fields.append(dict(field=name,relative_error=float(relative)))
        step=anchor['step'];bv=anchor['base']
        alloc['source']+=weighted([step*(p-b) for p,b in zip(value['production'],bv['production'],strict=True)],width,mass)
        alloc['heat']+=weighted([step*(value['gamma'][j]*value['mean'][j]-bv['gamma'][j]*bv['mean'][j]) for j in range(4)],width,mass)
        alloc['work']+=delta_work
        alloc['background_work']+=weighted([p-b for p,b in zip(value['bgwork'],bv['bgwork'],strict=True)],width,mass)
        alloc['remaining']=weighted([p-b for p,b in zip(endpoint['energy'],anchor['end']['energy'],strict=True)],width,mass)
        alloc['remaining_background']=weighted([p-b for p,b in zip(endpoint['bank'],anchor['end']['bank'],strict=True)],width,mass)
        result['steps'].append(dict(step=i+1,branch=anchor['branch'],normalized_root_residual_decimal=str(error),iterations=iterations,constraint_transfer_decimal=str(correction),fields=fields,
            work_response_error_J_decimal=str(dec(saved['diagnostics']['physical_work_change_J'])-delta_work)))
        incoming=endpoint
    check(result['reference_roots']==74 and result['native_physical_pairs']==74,'all finer native/reference steps independently checked')
    response_error=abs(work-dec(response['physical_work_change_J']));check(response_error<D('1e-8'),'finer finite work absolute precision')
    allocation_residual=alloc['source']-alloc['heat']-alloc['remaining']-alloc['work'];check(abs(allocation_residual)<D('1e-8'),'finer finite energy allocation closure')
    coarse_trial=next(t for t in coarse_proof['trajectories'] if t['family']=='actual_input' and t['epsilon']==.001 and t['sign']==1)
    coarse_work=D(coarse_trial['reference_work_change_J_decimal']);prediction=dec(response['coarse_prediction_J'])
    shift=work-coarse_work;numerical=abs(shift)/abs(prediction);prediction_error=abs(work-prediction)/abs(prediction)
    check((numerical<=D('.01'))==response['time_gate_passed'] and (prediction_error<=D('.1'))==response['finer_prediction_gate_passed'],'independent original time/prediction decisions')
    # Independent fine JVP contraction; only funding direction2was produced.
    before=read(raw['product']['initial_tangent']);a=base;fine_derivative=LD(0)
    for i,b in enumerate(states):
        after=read(raw['product']['steps'][i]['tangent']);ta,tb=int(a['tau']),int(b['tau']);dt=LD(raw['prefix_settings']['dt_mom'] if i<32 else raw['settings']['dt_mom'])
        mid=(a['Nsqr'][2:4,2:4,:3,ta].astype(LD)+b['Nsqr'][2:4,2:4,:3,tb].astype(LD))/2
        dm=(before['Nsqr'][2:4,2:4,:3,ta].astype(LD)+after['Nsqr'][2:4,2:4,:3,tb].astype(LD))/2
        wv=base['area_t'][2:4,2:4,None].astype(LD)*np.array([float(v) for v in width[:3]],dtype=LD)
        fine_derivative+=LD(raw['settings']['rho_0'])*dt*np.sum((after['kappaM'][2:4,2:4,:3].astype(LD)*mid+b['kappaM'][2:4,2:4,:3].astype(LD)*dm)*wv)
        a=b;before=after
    fine_prediction=D('.001')*dec(fine_derivative);fine_prediction_error=abs(work-fine_prediction)/abs(fine_prediction)
    check(fine_prediction_error<=D('.1'),'independent finer useful-change prediction')
    coarse_raw=json.loads(checked(primary['coarse_response']).read_text());trial=next(t for t in coarse_raw['trajectories'] if t['family']=='actual_input' and t['epsilon']==.001 and t['sign']==1)
    ca=dict(source=ZERO,heat=ZERO,remaining=ZERO,work=coarse_work,background_work=ZERO,remaining_background=ZERO)
    for row in trial['steps']:
        dt=dec(original['prefix_settings']['dt_mom'] if row['step']<=16 else original['settings']['dt_mom'])
        ca['source']+=weighted([dt*dec(v) for v in row['diagnostics']['delta_production']],width,mass)
        ca['heat']+=weighted([dec(v) for v in row['diagnostics']['delta_heat']],width,mass)
        ca['background_work']+=weighted([dec(v) for v in row['diagnostics']['delta_background_work']],width,mass)
    ca['remaining']=weighted([dec(v) for v in trial['steps'][-1]['delta']['energy']],width,mass)
    ca['remaining_background']=weighted([dec(v) for v in trial['steps'][-1]['delta']['bank']],width,mass)
    difference={n:alloc[n]-ca[n] for n in alloc}
    difference_residual=difference['source']-difference['heat']-difference['remaining']-difference['work']
    check(abs(difference_residual)<D('1e-8'),'paired finite energy time-effect decomposition')
    result.update(status='verified',stage='complete',matched_time_effect_admitted=bool(numerical<=D('.01') and prediction_error<=D('.1')),
        finer_effect_J_decimal=str(work),coarse_effect_J_decimal=str(coarse_work),finer_response_error_J=float(response_error),
        time_effect_shift_J_decimal=str(shift),time_error_fraction=float(numerical),maximum_numerical_error_fraction=.01,
        candidate_prediction_J=float(prediction),finer_prediction_error_fraction=float(prediction_error),fine_native_derivative_J=float(fine_derivative),fine_own_prediction_error_fraction=float(fine_prediction_error),
        finer_response_allocation_J={n:str(v) for n,v in alloc.items()},coarse_response_allocation_J={n:str(v) for n,v in ca.items()},time_response_allocation_difference_J={n:str(v) for n,v in difference.items()},paired_allocation_residual_J=str(difference_residual),
        native_physical_metrics=baseline_metrics,independent_precision=90,
        scope='Single declared useful+0.001fund2point under full uniform halving of selected37step two-phase schedule. Original1percent time and10percent prediction criteria. All74native physical pairs and74independent90digit roots. Paired screen, not a continuum bound or74step full-observer/reverse admission.',
        original_ordinary_native_Taylor_gate_cleared=False,
        decision='Matched full-horizon time-effect screen passes; remaining finite range/source/nonlinear/global gates stay open.' if numerical<=D('.01') and prediction_error<=D('.1') else 'Retain time-effect/prediction failure; localize saved paired energy allocations before any more scales/horizons/fits.')


try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({n:result.get(n) for n in ('status','stage','matched_time_effect_admitted','time_error_fraction','finer_response_error_J','native_physical_pairs','reference_roots','reference_evaluations','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
