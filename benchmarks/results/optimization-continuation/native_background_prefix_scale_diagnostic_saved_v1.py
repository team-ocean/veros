"""Independent full-native products, control, observer and concurrent energy checks."""
import ast
import textwrap
import hashlib
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np
from scipy.optimize import brentq
from native_wbank_spectral_audit_v1 import spectral_reference

B=Path(__file__).resolve().parent
SP=B/'native-background-prefix-scale-diagnostic-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-prefix-scale-diagnostic-saved-v1.json'
assert not OUT.exists();START=time.perf_counter();LD=np.longdouble
result=dict(status='running',checks=0,physical_pairs=0,FD=[],new_native_steps=0,AD_calls=0)


def ref(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item['path'])==item,item['path'];return Path(item['path'])


def read(item):
    with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}


def check(condition,name):
    result['checks']+=1;assert bool(condition),name


def functions(item,names,scope):
    p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    check(len(nodes)==len(names),'frozen independent functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),scope)


def features(a,b,normalization,settings):
    t0,t1=int(a['tau']),int(b['tau']);r=(slice(2,4),slice(2,4));sl=(*r,slice(None),t1)
    energy,coefficient=normalization['energy'].astype(LD),normalization['coefficient'].astype(LD)
    bank_ref=LD(normalization['background']);boundary=normalization['boundary'].astype(LD)
    nmid=.5*(a['Nsqr'][2:4,2:4,:,t0].astype(LD)+b['Nsqr'][2:4,2:4,:,t1].astype(LD));gamma=LD(settings['c_eps'])*np.sqrt(nmid/2)
    mean=b['tke_diss'][r].astype(LD)/gamma;k=b['kappaM'][r].astype(LD)
    h=b['dzt'].astype(LD);width=b['dzw'].astype(LD).copy();width[-1]/=2;imported=np.zeros_like(mean)
    for i in range(3):
        flux=LD(settings['alpha_tke'])*.5*(k[...,i]+k[...,i+1])*(mean[...,i+1]-mean[...,i])/h[i+1]
        imported[...,i]+=flux/width[i];imported[...,i+1]-=flux/width[i+1]
    dt=LD(settings['dt_tracer'])
    return np.concatenate((b['temp'][sl].astype(LD).ravel(),(b['salt'][sl].astype(LD)-35).ravel(),(b['tke'][sl].astype(LD)/LD('1e-6')).ravel(),
        (b['kappaH'][r][...,:-1].astype(LD)/coefficient[...,:-1]).ravel(),b['u'][sl].astype(LD).ravel(),b['v'][sl].astype(LD).ravel(),
        (dt*b['K_diss_v'][r].astype(LD)/energy).ravel(),(dt*b['P_diss_v'][r].astype(LD)/energy).ravel(),(dt*b['tke_diss'][r].astype(LD)/energy).ravel(),(dt*imported/energy).ravel(),
        (b['research_background_energy'][r].astype(LD)/bank_ref).ravel(),(b['research_background_kappa'][r][...,:-1].astype(LD)/LD('2e-5')).ravel(),
        (dt*b['research_background_work'][r].astype(LD)/bank_ref).ravel(),b['research_background_factor'][r].astype(LD).ravel(),(b['research_boundary_pe_flux'][r].astype(LD)/boundary).ravel()))


def run():
    checked(SPEC['producer']);raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());checked(raw['producer']);check(raw['status']=='measured' and raw['stage']=='complete' and raw['native_evaluations']==148 and raw['AD_calls']==0,'complete four diagnostic trajectories');check(all(x['passed'] for x in raw['checks']),'producer prerequisites');check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean resource guard')
    for n in ('policy','primitive','simulation_helper','carry_helper'):checked(primary[n])
    for item in primary['native_sources']:checked(item)
    forward=json.loads(checked(primary['candidate_forward_report']).read_text());candidate=json.loads(checked(primary['candidate_forward_verification']).read_text());check(candidate['status']=='verified' and candidate['candidate_forward_products_admitted'] and not candidate['candidate_positive_Taylor_gate_passed'],'original forward success and Taylor failure preserved')
    proof=json.loads(checked(primary['primal_verification']).read_text());native=json.loads(checked(proof['parent']).read_text());native_spec=json.loads(checked(native['specification']).read_text());canonical=next(c for c in native['cases'] if c['label']=='limited-heating')
    calibration=json.loads(checked(native_spec['spectral_oracle_verification']).read_text());cal=json.loads(checked(calibration['specification']).read_text());solver=dict(np=np,LD=LD);functions(cal['solver_helper'],{'matrix','solve','shear_source'},solver);functions(cal['column_helper'],{'bank_flux'},solver);constants={}
    for node in ast.parse(checked(cal['eos']).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),'frozen-EOS','eval'),{},constants)
    transform=json.loads(checked(SPEC['physical_helper_transform']).read_text());text=checked(transform['variant']).read_text()
    for edit in reversed(transform['changes']):check(text.count(edit['variant'])==1,'declared physical-oracle edit');text=text.replace(edit['variant'],edit['original'])
    check(text==checked(transform['original']).read_text(),'all other physical audit equations unchanged')
    physics=dict(np=np,LD=LD,check=check,brentq=brentq,spectral_reference=spectral_reference);functions(transform['variant'],{'audit_pair'},physics)
    base=read(canonical['initial']);settings=raw['settings'];prefix=raw['prefix_settings'];rho=LD(settings['rho_0']);width=base['dzw'].astype(LD).copy();width[-1]/=2;wv=base['area_t'][2:4,2:4].astype(LD)[...,None]*width
    check(settings==forward['settings'] and prefix==forward['prefix_settings'],'same fixed candidate schedule')
    # Independent product rule for physical work, using saved carry tangents.
    product=forward['streamed_products'][2];old=read(product['initial_tangent']);a=read(forward['baseline']['initial']);direct=LD(0);scale=LD(0)
    for step,item in enumerate(product['steps']):
        b=read(forward['baseline']['states'][step]);new=read(item['tangent']);t0,t1=int(a['tau']),int(b['tau']);dt=LD(prefix['dt_mom'] if step<16 else settings['dt_mom']);sl=(slice(2,4),slice(2,4),slice(0,3));nmid=.5*(a['Nsqr'][(*sl,t0)].astype(LD)+b['Nsqr'][(*sl,t1)].astype(LD));dn=.5*(old['Nsqr'][(*sl,t0)].astype(LD)+new['Nsqr'][(*sl,t1)].astype(LD));k=b['kappaM'][sl].astype(LD);dk=new['kappaM'][sl].astype(LD);one=dt*rho*wv[...,:3]*dk*nmid;two=dt*rho*wv[...,:3]*k*dn;direct+=np.sum(one+two);scale+=np.sum(abs(one)+abs(two));a=b;old=new
    initial=rho*np.sum(base['tke'][2:4,2:4,:,int(base['tau'])].astype(LD)*wv);observer=LD(candidate['cumulative_allocation_Jacobian_per_initial_physical_bank'][5][2])*initial;check(abs(direct-observer)<=500*np.finfo(float).eps*(scale+abs(observer)),'independent physical-work tangent identity');baseline=LD(candidate['baseline_physical_work_decimal']);totals={};details=[]
    definitions=[(epsilon,sign) for epsilon in primary['diagnostic_scales'] for sign in (-1,1)]
    for (epsilon,sign),row in zip(definitions,raw['trajectories'],strict=True):
        point=np.array([1.,1.,1.+sign*epsilon]);a=read(row['initial']);check(np.array_equal(point,row['point']) and a.keys()==base.keys() and all(np.array_equal(a[n],base[n]) for n in base if n!='research_background_energy'),'only same-branch diagnostic funds changed');funds=primary['background_reference']*np.broadcast_to(np.r_[point,0.],a['research_background_energy'].shape)*a['maskW'];check(np.array_equal(a['research_background_energy'],funds),'independent diagnostic control map');total=LD(0);metrics=[]
        for step,item in enumerate(row['states']):
            b=read(item);active=prefix if step<16 else settings;trial=dict(label='ample-scale' if step<2 else 'limited-scale',background_pattern=a['research_background_energy'][2,2].tolist(),surface_temperature_flux=float(a['forc_temp_surface'][2,2]));metric=physics['audit_pair'](a,b,active,trial,primary['physical_criteria'],solver,constants);check(metric['active_background_interfaces']==([] if step<2 else [2]*4),'same first2ample and thirdlimited branch');t0,t1=int(a['tau']),int(b['tau']);nmid=.5*(a['Nsqr'][2:4,2:4,:3,t0].astype(LD)+b['Nsqr'][2:4,2:4,:3,t1].astype(LD));total+=LD(active['dt_mom'])*rho*np.sum(b['kappaM'][2:4,2:4,:3].astype(LD)*nmid*wv[...,:3]);metrics.append(metric);result['physical_pairs']+=1;a=b
        check(len(metrics)==37 and float(a['time'])==309.375,'same37step diagnostic horizon');totals[(epsilon,sign)]=total;change=total-baseline;prediction=LD(sign*epsilon)*direct;details.append(dict(epsilon=epsilon,sign=sign,work_decimal=str(total),change_J=float(change),predicted_change_J=float(prediction),signed_remainder_J=float(change-prediction),maximum_physical_bank_relative_error=max(m['maximum_physical_bank_relative_error'] for m in metrics)))
    slopes=[]
    for epsilon in primary['diagnostic_scales']:
        slope=(totals[(epsilon,1)]-totals[(epsilon,-1)])/(2*LD(epsilon));even=.5*(totals[(epsilon,1)]+totals[(epsilon,-1)])-baseline;slopes.append(dict(epsilon=epsilon,central_slope_J=float(slope),relative_error_to_direct_AD=float(abs(slope-direct)/abs(direct)),absolute_error_J_per_normalized_fund=float(abs(slope-direct)),even_remainder_J=float(even)))
    original=[]
    for epsilon in [.001,.0003]:
        plus=next(t for t in candidate['Taylor_trials'] if t['epsilon']==epsilon and t['sign']==1);minus=next(t for t in candidate['Taylor_trials'] if t['epsilon']==epsilon and t['sign']==-1);slope=(LD(plus['physical_work_change_J'])-LD(minus['physical_work_change_J']))/(2*LD(epsilon));original.append(dict(epsilon=epsilon,central_slope_J=float(slope),relative_error_to_direct_AD=float(abs(slope-direct)/abs(direct))))
    large_max=max(s['relative_error_to_direct_AD'] for s in slopes);small_min=min(s['relative_error_to_direct_AD'] for s in original);improvement=small_min/large_max if large_max else float('inf');support=bool(improvement>=10);check(result['physical_pairs']==148,'all148new diagnostic physical pairs');result.update(status='verified',direct_physical_work_derivative_J=float(direct),observer_derivative_difference_J=float(abs(direct-observer)),original_small_contrast_slopes=original,larger_diagnostic_slopes=slopes,minimum_small_to_worst_large_error_improvement=float(improvement),strong_scale_dependent_floor_evidence=support,diagnostic_trials=details,original_Taylor_failure_preserved=True,candidate_segmented_reverse_admitted=False,decision='Central slopes approach independent AD strongly as contrast increases, supporting a native rounding/conditioning floor at original Taylor radii. Original Taylor gate remains failed; no candidate/reverse/finite-point admission.' if support else 'Larger same-branch contrasts do not provide strong floor separation. Preserve original Taylor failure and inspect native derivative/response conditioning before any reverse or adoption.')
try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,scope='Diagnostic0.05/0.1radii only. All original0.001/0.0003Taylor/minimum1.8criteria and failures preserved. Scale convergence is empirical evidence, not a certified high-precision reference or proof of zero derivative bias.')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','strong_scale_dependent_floor_evidence','minimum_small_to_worst_large_error_improvement','physical_pairs','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
