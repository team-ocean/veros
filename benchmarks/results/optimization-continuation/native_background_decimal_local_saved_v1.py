"""Independent90digit augmented-propagator audit of the conditional reference."""
from pathlib import Path
from decimal import Decimal as D,getcontext
import ast,decimal,hashlib,json,time,traceback
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'native-background-decimal-local-saved-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-background-decimal-local-saved-v1.json';assert not OUT.exists();START=time.perf_counter();getcontext().prec=90
result=dict(status='running',checks=0,new_native_steps=0,AD_calls=0)
def ref(p):
 p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(x):
 assert ref(x['path'])==x,x['path'];return Path(x['path'])
def read(x):
 with np.load(checked(x),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def dec(x):return D.from_float(float(x))
def check(v,name):
 result['checks']+=1;assert bool(v),name

def augmented_moments(old,source,matrix):
    # Propagate [energy, time-normalized integral, constant source] directly.
    dt=scope['dt'];zero=D(0);initial=list(old)+[zero]*4+[D(1)];term=list(initial);total=list(initial)
    for order in range(1,256):
        next_term=[dt*(sum((matrix[i][j]*term[j] for j in range(4)),zero)+source[i]*term[8]) for i in range(4)]+term[:4]+[zero]
        term=[v/D(order) for v in next_term];total=[a+b for a,b in zip(total,term,strict=True)]
        if order>2 and max(abs(v) for v in term)<D('1e-80'):break
    else:raise AssertionError('independent augmented series term cap')
    return total[:4],total[4:8],order

def run():
    global scope
    checked(SPEC['producer']);parent=json.loads(checked(SPEC['parent']).read_text());pspec=json.loads(checked(parent['specification']).read_text());source=checked(parent['producer']);check(parent['status']=='measured' and parent['stage']=='complete' and parent['root_solves']==11,'complete70digit reference');check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean reference guard')
    functions=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef)];working=dict(status='running',stage='source',checks=0,root_solves=0,residual_evaluations=0,new_native_steps=0,AD_calls=0,roots=[]);scope=dict(D=D,np=np,Path=Path,ast=ast,json=json,hashlib=hashlib,time=time,decimal=decimal,ZERO=D(0),ONE=D(1),TWO=D(2),SPEC=pspec,result=working,START=time.perf_counter(),__file__=str(source),primary_bank_reference=float(pspec['background_reference']));exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),scope);scope['save']=lambda:None;scope['moments']=augmented_moments;scope['run']();check(working['status']=='measured' and working['root_solves']==11,'independent90digit augmented reference complete')
    differences=[]
    for original,again in zip(parent['roots'],working['roots'],strict=True):
        check(original['label']==again['label'],'same root control labels');difference=abs(D(original['physical_work_J_decimal'])-D(again['physical_work_J_decimal']));check(difference<D('1e-28'),'70to90digit physical work convergence');check(max(abs(D(a)-D(b)) for a,b in zip(original['kappa'],again['kappa'],strict=True))<D('1e-40') and abs(D(original['fraction'])-D(again['fraction']))<D('1e-40'),'independent mean/fraction convergence');differences.append(dict(label=original['label'],physical_work_difference_J_decimal=str(difference)))
    check(all(t['passes_original_order'] for t in working['Taylor_orders']),'all local ideal/actual-input Taylor orders pass original1.8');check(abs(D(working['reference_derivative_J_decimal'])-D(parent['reference_derivative_J_decimal']))<D('1e-20'),'reference derivative precision convergence')
    native=json.loads(checked(pspec['native_report']).read_text());a0=read(pspec['initial']);b0=read(pspec['endpoint']);dt=scope['dt'];width=scope['width'];rho=dec(native['prefix_settings']['rho_0']);source_roots={r['label']:r for r in working['roots']};base_root=source_roots['baseline'];root_work0=D(base_root['physical_work_J_decimal']);gradient=D(working['reference_derivative_J_decimal'])
    def native_work(a,b):
        t0,t1=int(a['tau']),int(b['tau']);total=D(0)
        for i in range(2,4):
            for j in range(2,4):
                total+=rho*dec(a['area_t'][i,j])*dt*sum((dec(b['kappaM'][i,j,k])*(dec(a['Nsqr'][i,j,k,t0])+dec(b['Nsqr'][i,j,k,t1]))/D(2)*width[k] for k in range(3)),D(0))
        return total
    def components(a,b,root_work):
        bank=[dec(v) for v in a['research_background_energy'][2,2]];coefficients=[dec(v) for v in b['kappaM'][2,2]]+[dec(b['research_background_factor'][2,2])];_,fixed=scope['evaluate'](coefficients,bank);stored=native_work(a,b);coefficient=fixed['physical_work_J']-root_work;assembly=stored-fixed['physical_work_J'];check(abs(coefficient+assembly-(stored-root_work))<D('1e-60'),'stored coefficient and assembly error identity');return dict(native=stored,root=root_work,coefficient=coefficient,assembly=assembly)
    base=components(a0,b0,root_work0);trials=[];native_orders=[];maximum_error=D(0);maximum_curvature=D(0)
    for ray in pspec['rays']:
        a,b=read(ray['initial']),read(ray['endpoint']);key='actual_input-'+str(ray['epsilon'])+'-'+str(ray['sign']);root_work=D(source_roots[key]['physical_work_J_decimal']);v=components(a,b,root_work);native_change=v['native']-base['native'];reference_change=root_work-root_work0;prediction=D(ray['sign'])*D(str(ray['epsilon']))*gradient;reference_remainder=abs(reference_change-prediction);native_remainder=abs(native_change-prediction);error=native_change-reference_change;maximum_error=max(maximum_error,abs(error));maximum_curvature=max(maximum_curvature,reference_remainder);trials.append(dict(epsilon=ray['epsilon'],sign=ray['sign'],native_field_change_J_decimal=str(native_change),reference_change_J_decimal=str(reference_change),response_error_J_decimal=str(error),reference_remainder_J_decimal=str(reference_remainder),native_field_remainder_J_decimal=str(native_remainder),stored_coefficient_response_error_J_decimal=str(v['coefficient']-base['coefficient']),assembly_response_error_J_decimal=str(v['assembly']-base['assembly'])))
    for sign in (-1,1):
        first=next(t for t in trials if t['sign']==sign and t['epsilon']==.001);second=next(t for t in trials if t['sign']==sign and t['epsilon']==.0003);order=(D(second['native_field_remainder_J_decimal'])/D(first['native_field_remainder_J_decimal'])).ln()/(D('.0003')/D('.001')).ln();native_orders.append(dict(sign=sign,order=float(order),passes_original_order=order>=D('1.8')))
    ratio=maximum_error/maximum_curvature;result.update(status='verified',conditional_local_reference_admitted=True,independent_precision=90,reference_root_solves_replayed=working['root_solves'],reference_residual_evaluations=working['residual_evaluations'],physical_work_precision_differences=differences,maximum_reference_work_difference_J=float(max(D(x['physical_work_difference_J_decimal']) for x in differences)),reference_derivative_relative_error_to_native=working['derivative_relative_error'],reference_Taylor_orders=working['Taylor_orders'],native_conditional_Taylor_orders=native_orders,response_error_decomposition=trials,maximum_native_response_error_J=float(maximum_error),maximum_resolved_curvature_J=float(maximum_curvature),native_error_to_reference_curvature_ratio=float(ratio),native_arithmetic_dominates_local_curvature=ratio>D(1000),full37step_native_Taylor_gate_cleared=False,baseline_error_decomposition_J={k:str(v) for k,v in base.items() if k not in ('native','root')},decision='Independent augmented propagation and90digit arithmetic reproduce the70digit roots, local derivative and quadratic curvature. Native stored-field response errors are quantified separately. Local reference diagnosis does not clear the original full37step native Taylor gate or admit a scheme.')
try:run()
except Exception:result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,scope='Independent TKE moment calculation and precision replay; CN/root residual structure shared and frozen, baseline native/AD agreement independently required. Conditional local equations only; full37step native gate remains failed.');OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','conditional_local_reference_admitted','maximum_reference_work_difference_J','reference_derivative_relative_error_to_native','native_error_to_reference_curvature_ratio','native_conditional_Taylor_orders','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
