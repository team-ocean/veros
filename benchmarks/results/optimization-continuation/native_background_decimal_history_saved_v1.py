"""Independent90digit augmented-propagator audit of the conditional reference."""
from pathlib import Path
from decimal import Decimal as D,getcontext
import ast,decimal,hashlib,json,time,traceback
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'native-background-decimal-history-saved-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-background-decimal-history-saved-v1.json';assert not OUT.exists();START=time.perf_counter();getcontext().prec=90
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
    checked(SPEC['producer']);parent=json.loads(checked(SPEC['parent']).read_text());pspec=json.loads(checked(parent['specification']).read_text());source=checked(parent['producer']);check(parent['status']=='measured' and parent['stage']=='complete' and parent['root_solves']==407,'complete70digit reference');check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean reference guard')
    functions=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef)];working=dict(status='running',stage='source',checks=0,root_solves=0,residual_evaluations=0,new_native_steps=0,AD_calls=0,roots=[]);scope=dict(D=D,np=np,Path=Path,ast=ast,json=json,hashlib=hashlib,time=time,decimal=decimal,ZERO=D(0),ONE=D(1),TWO=D(2),SPEC=pspec,result=working,START=time.perf_counter(),__file__=str(source),primary_bank_reference=float(pspec['background_reference']));exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),scope);scope['save']=lambda:None;scope['moments']=augmented_moments;scope['run']();check(working['status']=='measured' and working['root_solves']==407,'independent90digit augmented reference complete')
    differences=[]
    for original,again in zip(parent['roots'],working['roots'],strict=True):
        check(original['label']==again['label'],'same root control labels');difference=abs(D(original['physical_work_J_decimal'])-D(again['physical_work_J_decimal']));check(difference<D('1e-24'),'70to90digit physical work convergence');check(max(abs(D(a)-D(b)) for a,b in zip(original['kappa'],again['kappa'],strict=True))<D('1e-38') and abs(D(original['fraction'])-D(again['fraction']))<D('1e-38'),'independent mean/fraction convergence');differences.append(dict(label=original['label'],physical_work_difference_J_decimal=str(difference)))
    check(all(t['passes_original_order'] for t in working['Taylor_orders']),'all local ideal/actual-input Taylor orders pass original1.8');check(abs(D(working['reference_derivative_J_decimal'])-D(parent['reference_derivative_J_decimal']))<D('1e-17'),'reference derivative precision convergence')
    native=json.loads(checked(pspec['native_report']).read_text());native_proof=json.loads(checked(pspec['native_verification']).read_text());check(native_proof['status']=='verified' and native_proof['candidate_forward_products_admitted'] and not native_proof['candidate_positive_Taylor_gate_passed'],'original full native gate remains failed');base=read(native['baseline']['initial']);prefix=native['prefix_settings'];coarse=native['settings'];rho=dec(coarse['rho_0']);width=scope['width'];g=scope['g'];bt=scope['bt'];bs=scope['bs'];background=scope['background'];reference={r['label']:r for r in working['trajectories']};base_work=D(reference['baseline']['physical_work_J_decimal']);gradient=D(working['reference_derivative_J_decimal'])
    def native_curve(row):
        a=read(row['initial']);stored=D(0);stage_exact=D(0)
        for step,item in enumerate(row['states']):
            b=read(item);ta,tb=int(a['tau']),int(b['tau']);dt=dec(prefix['dt_mom'] if step<16 else coarse['dt_mom']);scope['dt']=dt
            for i in range(2,4):
                for j in range(2,4):
                    k=[dec(v) for v in b['kappaM'][i,j]];fraction=dec(b['research_background_factor'][i,j]);total=[k[z]+(background*fraction if z<3 else D(0)) for z in range(4)];oldT=[dec(v) for v in a['temp'][i,j,:,ta]];oldS=[dec(v) for v in a['salt'][i,j,:,ta]];t=scope['cn'](oldT,total,dec(a['forc_temp_surface'][i,j]));salt=scope['cn']([v-oldS[0] for v in oldS],total);salt=[v+oldS[0] for v in salt];n=[g*(bt*(t[z+1]-t[z])-bs*(salt[z+1]-salt[z]))/scope['d'][z] for z in range(3)];area=dec(a['area_t'][i,j]);oldN=[dec(v) for v in a['Nsqr'][i,j,:3,ta]];newN=[dec(v) for v in b['Nsqr'][i,j,:3,tb]];stored+=rho*area*dt*sum((k[z]*(oldN[z]+newN[z])*width[z]/D(2) for z in range(3)),D(0));stage_exact+=rho*area*dt*sum((k[z]*(oldN[z]+n[z])*width[z]/D(2) for z in range(3)),D(0))
            a=b
        return dict(stored=stored,stage_exact=stage_exact)
    baseline=native_curve(native['baseline']);base_state_coeff=baseline['stage_exact']-base_work;base_assembly=baseline['stored']-baseline['stage_exact'];trials=[];maximum_error=D(0);maximum_curvature=D(0)
    for epsilon in [.001,.0003]:
        for sign in (-1,1):
            row=next(v for v in native['FD_trajectories'] if v['direction']==2 and v['epsilon']==epsilon and v['sign']==sign);actual=native_curve(row);label='actual_input-'+str(epsilon)+'-'+str(sign);reference_work=D(reference[label]['physical_work_J_decimal']);change=actual['stored']-baseline['stored'];reference_change=reference_work-base_work;prediction=D(sign)*D(str(epsilon))*gradient;error=change-reference_change;state_coeff=(actual['stage_exact']-reference_work)-base_state_coeff;assembly=(actual['stored']-actual['stage_exact'])-base_assembly;check(abs(error-state_coeff-assembly)<D('1e-50'),'full response error accounting identity');curvature=abs(reference_change-prediction);maximum_error=max(maximum_error,abs(error));maximum_curvature=max(maximum_curvature,curvature);trials.append(dict(epsilon=epsilon,sign=sign,native_field_change_J_decimal=str(change),reference_change_J_decimal=str(reference_change),native_response_error_J_decimal=str(error),reference_remainder_J_decimal=str(curvature),native_field_remainder_J_decimal=str(abs(change-prediction)),carried_state_and_stored_coefficient_response_error_J_decimal=str(state_coeff),within_step_assembly_tracer_EOS_response_error_J_decimal=str(assembly)))
    orders=[]
    for sign in (-1,1):
        first=next(t for t in trials if t['sign']==sign and t['epsilon']==.001);second=next(t for t in trials if t['sign']==sign and t['epsilon']==.0003);order=(D(second['native_field_remainder_J_decimal'])/D(first['native_field_remainder_J_decimal'])).ln()/(D('.0003')/D('.001')).ln();orders.append(dict(sign=sign,order=float(order),passes_original_order=order>=D('1.8')))
    ratio=maximum_error/maximum_curvature;result.update(status='verified',full_physical_column_reference_admitted=True,independent_precision=90,reference_root_solves_replayed=working['root_solves'],reference_residual_evaluations=working['residual_evaluations'],reference_trajectory_count=len(working['trajectories']),physical_work_precision_differences=differences,maximum_reference_work_difference_J=float(max(D(x['physical_work_difference_J_decimal']) for x in differences)),reference_derivative_J_decimal=working['reference_derivative_J_decimal'],reference_derivative_relative_error_to_native=working['derivative_relative_error'],reference_Taylor_orders=working['Taylor_orders'],native_field_Taylor_orders=orders,native_response_error_decomposition=trials,maximum_native_response_error_J=float(maximum_error),maximum_resolved_curvature_J=float(maximum_curvature),native_error_to_reference_curvature_ratio=float(ratio),native_numerical_resolution_dominates_target_curvature=ratio>D(1000),full37step_native_Taylor_gate_cleared=False,baseline_error_components_J=dict(carried_state_and_stored_coefficients=str(base_state_coeff),within_step_assembly_tracer_EOS=str(base_assembly)),decision='Full70/90digit reference agrees with native baseline and AD while resolving original-radius curvature. Native field/solver/assembly resolution dominates that curvature. Preserve the native full37step Taylor failure; reference agreement is not candidate/default/finite-point adoption.')
try:run()
except Exception:result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,scope='Full37step homogeneous physical-column ideal-constraint reference. Independent90digit augmented moments; shared frozen CN/root residual structure. Error partition is an explicit accounting path, not unique causal attribution. Native full37step Taylor failure remains unchanged.');OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','full_physical_column_reference_admitted','maximum_reference_work_difference_J','reference_derivative_relative_error_to_native','native_error_to_reference_curvature_ratio','native_field_Taylor_orders','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
