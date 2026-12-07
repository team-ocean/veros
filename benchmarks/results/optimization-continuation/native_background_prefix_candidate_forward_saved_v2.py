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
SP=B/'native-background-prefix-candidate-forward-saved-v2-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-prefix-candidate-forward-saved-v2.json'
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
    checked(SPEC['producer']);raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());checked(raw['producer']);check(raw['status']=='measured' and raw['stage']=='complete' and raw['native_evaluations']==703 and raw['AD_calls']==111 and raw['ordinary_steps']==592 and raw['control_AD_calls']==3 and raw['observer_AD_calls']==111,'complete fixed37step candidate batch');check(all(x['passed'] for x in raw['checks']),'producer prerequisites');check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean resource guard')
    for n in ('policy','primitive','simulation_helper','carry_helper'):checked(primary[n])
    for item in primary['native_sources']:checked(item)
    mechanism=json.loads(checked(primary['constant_salt_verification']).read_text());check(mechanism['status']=='verified' and mechanism['constant_salt_arithmetic_mechanism_admitted'],'V10constant-salt mechanism verified');change=json.loads(checked(primary['source_change']).read_text());text=checked(change['variant']).read_text()
    for edit in reversed(change['changes']):check(text.count(edit['variant'])==1,'declared salt arithmetic edit');text=text.replace(edit['variant'],edit['original'])
    check(text==checked(change['original']).read_text(),'all other physics and derivative equations unchanged');salt_probe=json.loads(checked(primary['salt_probe']).read_text())
    selection=json.loads(checked(primary['candidate_selection']).read_text());candidate=json.loads(checked(primary['candidate_report']).read_text());prior_verification=json.loads(checked(primary['candidate_verification']).read_text());check(selection['selected_candidate']['admitted_for_derivative_validation'] and prior_verification['status']=='verified','fixed candidate independently selected');criteria=json.loads(checked(primary['finite_criteria_source']).read_text())['finite_trial_criteria'];check(criteria['minimum_Taylor_order']==1.8 and criteria['maximum_prediction_error_fraction']==.1 and criteria['maximum_numerical_error_fraction']==.01,'original finite and Taylor criteria')
    proof=json.loads(checked(primary['primal_verification']).read_text());native=json.loads(checked(proof['parent']).read_text());native_spec=json.loads(checked(native['specification']).read_text());canonical=next(c for c in native['cases'] if c['label']=='limited-heating')
    calibration=json.loads(checked(native_spec['spectral_oracle_verification']).read_text());cal=json.loads(checked(calibration['specification']).read_text());solver=dict(np=np,LD=LD);functions(cal['solver_helper'],{'matrix','solve','shear_source'},solver);functions(cal['column_helper'],{'bank_flux'},solver);constants={}
    for node in ast.parse(checked(cal['eos']).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),'frozen-EOS','eval'),{},constants)
    transform=json.loads(checked(SPEC['physical_helper_transform']).read_text());text=checked(transform['variant']).read_text()
    for edit in reversed(transform['changes']):check(text.count(edit['variant'])==1,'declared physical-oracle edit');text=text.replace(edit['variant'],edit['original'])
    check(text==checked(transform['original']).read_text(),'all other physical audit equations unchanged')
    physics=dict(np=np,LD=LD,check=check,brentq=brentq,spectral_reference=spectral_reference);functions(transform['variant'],{'audit_pair'},physics)
    base=read(canonical['initial']);normal=read(raw['normalization']);settings=raw['settings'];prefix=raw['prefix_settings'];expected=dict(settings);expected.update(dt_mom=.87890625,dt_tracer=.87890625,runlen=.87890625);check(prefix==expected and settings==native['settings'],'only fixed prefix time settings differ');crit=primary['criteria'];bank_ref=LD(primary['background_reference']);r=(slice(2,4),slice(2,4));h=base['dzt'].astype(LD);width=base['dzw'].astype(LD).copy();width[-1]/=2;wv=base['area_t'][r].astype(LD)[...,None]*width;volume=base['area_t'][r].astype(LD)[...,None]*h;rho=LD(settings['rho_0']);g=LD(settings['grav']);bt=LD(constants['betaT']);bs=LD(constants['betaS']);energy=normal['energy'].astype(LD)
    def control(a,z):
        check(a.keys()==base.keys() and all(np.array_equal(a[n],base[n]) for n in base if n!='research_background_energy'),'only declared initial funds differ');funds=float(bank_ref)*np.broadcast_to(np.r_[z,0.],a['research_background_energy'].shape)*a['maskW'];check(np.array_equal(a['research_background_energy'],funds),'independent initial funding map')
    def trajectory(row):
        a=read(row['initial']);metrics=[];observed=[]
        for step,item in enumerate(row['states']):
            b=read(item);active=prefix if step<16 else settings;trial=dict(label='ample-candidate' if step<2 else 'limited-candidate',background_pattern=a['research_background_energy'][2,2].tolist(),surface_temperature_flux=float(a['forc_temp_surface'][2,2]));metric=physics['audit_pair'](a,b,active,trial,primary['physical_criteria'],solver,constants);check(metric['active_background_interfaces']==([] if step<2 else [2]*4),'predicted physical funding branch');check(np.all(b['salt'][2:4,2:4,:,int(b['tau'])]==35),'exact constant salt through full candidate');t0,t1=int(a['tau']),int(b['tau']);nmid=.5*(a['Nsqr'][2:4,2:4,:3,t0].astype(LD)+b['Nsqr'][2:4,2:4,:3,t1].astype(LD));direct=LD(active['dt_mom'])*rho*np.sum(b['kappaM'][2:4,2:4,:3].astype(LD)*nmid*wv[...,:3]);check(np.isclose(direct,metric['physical_work_J'],rtol=500*np.finfo(float).eps,atol=0),'independent high-precision physical work contraction');metric['physical_work_J']=direct;metrics.append(metric);observed.append(features(a,b,normal,active));result['physical_pairs']+=1;a=b
        check(len(metrics)==37 and float(a['time'])==309.375 and int(a['itt'])==37,'complete candidate trajectory');return metrics,observed,a
    baseline=raw['baseline'];control(read(baseline['initial']),np.ones(3));check(primary['retained_states']==candidate['trajectories'][0]['states'],'retained baseline references bound')
    for step,(item,expected_item) in enumerate(zip(baseline['states'],primary['retained_states'],strict=True)):
        a,b=read(item),read(expected_item);check(a.keys()==b.keys() and all(np.allclose(a[n],b[n],rtol=primary['physical_criteria']['native_equation_rtol'],atol=primary['physical_criteria']['native_equation_atol']) if np.issubdtype(a[n].dtype,np.floating) else np.array_equal(a[n],b[n]) for n in a),'V9reference original numerical-equation parity')
        if step<3:
            known=read(salt_probe['trajectories'][0]['states'][step]);check(a.keys()==known.keys() and all(np.array_equal(a[n],known[n]) for n in a),'exactV10mechanism baseline replay')
    baseline_metrics,observed,final=trajectory(baseline)
    for f,item in zip(observed,baseline['step_features'],strict=True):check(np.allclose(f,read(item)['features'],rtol=1e-12,atol=1e-11),'independent phase-specific baseline observer')
    floating={n for n,v in base.items() if np.issubdtype(v.dtype,np.floating)};columns=[];sums=[]
    for index,product in enumerate(raw['streamed_products']):
        check(product['direction']==np.eye(3)[index].tolist(),'three independent original funding directions');initial=read(product['initial_tangent']);check(initial.keys()==floating,'complete floating input tangent')
        for n,v in initial.items():
            expected=np.zeros_like(base[n])
            if n=='research_background_energy':expected[...,index]=float(bank_ref)*base['maskW'][...,index]
            check(np.array_equal(v,expected),'independent analytic funding tangent')
        chain=[]
        for step,item in enumerate(product['steps']):
            tangent=read(item['tangent']);x=read(item['features']);check(tangent.keys()==floating and all(np.isfinite(v).all() and v.shape==base[n].shape for n,v in tangent.items()),'complete finite full-carry tangent');check(x['tangent'].shape==(208,) and np.isfinite(x['tangent']).all() and np.allclose(x['primal'],observed[step],rtol=1e-10,atol=1e-9),'independent phase observer and finite product');chain.append(x['tangent'].astype(LD))
        check(len(chain)==37,'all37phase-composed tangent steps');check(all(np.all(read(item['tangent'])['salt'][2:4,2:4]==0) for item in product['steps']),'exact zero full-history salt funding tangent');columns.append(chain[-1]);sums.append(np.sum(chain,axis=0))
    jac=np.stack(columns,axis=1);total_jac=np.stack(sums,axis=1);count=3;pe=rho*g*np.sum((-bt*jac[:16].reshape(2,2,4,count)+bs*jac[16:32].reshape(2,2,4,count))*(volume*base['zt'].astype(LD))[...,None],axis=(0,1,2));integrated=lambda lo,hi:rho*np.sum(total_jac[lo:hi].reshape(2,2,4,count)*(energy*wv)[...,None],axis=(0,1,2))
    source,heat,total_work=[integrated(lo,hi) for lo,hi in ((92,108),(124,140),(108,124))];remaining=rho*LD('1e-6')*np.sum(jac[32:48].reshape(2,2,4,count)*wv[...,None],axis=(0,1,2));bgwork=rho*bank_ref*np.sum(total_jac[184:200].reshape(2,2,4,count)*wv[...,None],axis=(0,1,2));bgremaining=rho*bank_ref*np.sum(jac[156:172].reshape(2,2,4,count)*wv[...,None],axis=(0,1,2));transport=total_jac[140:156].reshape(2,2,4,count)*(rho*energy*wv)[...,None];check(np.all(abs(transport.sum((0,1,2)))<=500*np.finfo(float).eps*np.sum(abs(transport),axis=(0,1,2))),'cumulative physical transport derivative conservative');imported=transport[:,:,1].sum((0,1));initial_energy=LD(baseline_metrics[0]['initial_TKE_J']);allocation=np.stack((pe,source,heat,remaining,imported,total_work-bgwork,bgwork,bgremaining))/initial_energy
    depleted=final['research_background_energy'][r].ravel()==0;bound=500*LD(np.finfo(float).eps)*max(1,float(np.max(abs(jac[156:172]))));check(np.all(jac[156:172][depleted]>=-bound),'feasible final depleted-bank tangents')
    def window(metrics):
        return np.asarray([LD(metrics[-1][n]) if n in ('remaining_TKE_J','remaining_background_J') else sum(LD(m[n]) for m in metrics) for n in SPEC['allocation_metrics']],dtype=LD)
    baseline_window=window(baseline_metrics);all_pass=True;entries=[];windows_saved=[];target_trials=[];reused=0
    for index in range(3):
        for epsilon in primary['FD_scales']:
            endpoints={};windows={}
            for sign in (-1,1):
                row=next(v for v in raw['FD_trajectories'] if v['direction']==index and v['epsilon']==epsilon and v['sign']==sign);controls=np.ones(3)+sign*epsilon*np.eye(3)[index];check(np.array_equal(controls,row['controls']),'ordinary controls');control(read(row['initial']),controls)
                if row['reused']:
                    check(index==2 and epsilon==.001 and sign==1 and row['initial']==candidate['trajectories'][1]['initial'] and row['states']==candidate['trajectories'][1]['states'],'exact previously verified finite-point reuse');reused+=37
                metrics,fs,_=trajectory(row);check(np.allclose(fs[-1],read(row['features'])['features'],rtol=1e-12,atol=1e-11),'independent final208feature observer');endpoints[sign]=fs[-1];windows[sign]=window(metrics);windows_saved.append(dict(direction=index,epsilon=epsilon,sign=sign,allocation_J=windows[sign].astype(float).tolist(),physical_work_decimal=str(windows[sign][5])))
                if index==2:
                    change=windows[sign][5]-baseline_window[5];prediction=sign*LD(epsilon)*allocation[5,2]*initial_energy;remainder=abs(change-prediction);target_trials.append(dict(epsilon=epsilon,sign=sign,physical_work_change_J=float(change),predicted_change_J=float(prediction),remainder_J=float(remainder),prediction_error_fraction=float(remainder/abs(prediction))))
            fd=(endpoints[1]-endpoints[-1])/(2*LD(epsilon));alloc_fd=(windows[1]-windows[-1])/(2*LD(epsilon)*initial_energy);errors=[float(np.linalg.norm(fd[lo:hi]-jac[lo:hi,index])) for _,lo,hi in primary['feature_groups']];norms=[float(np.linalg.norm(jac[lo:hi,index])) for _,lo,hi in primary['feature_groups']];passed=[e<=crit['FD_absolute']+crit['FD_relative']*n for e,n in zip(errors,norms)];ae=abs(alloc_fd-allocation[:,index]);ap=ae<=LD(str(crit['FD_absolute']))+LD(str(crit['FD_relative']))*abs(allocation[:,index]);all_pass=all_pass and all(passed) and bool(np.all(ap));entries.append(dict(direction=index,epsilon=epsilon,feature_groups_pass=passed,feature_group_errors=errors,allocation_pass=ap.tolist(),allocation_errors_per_initial_physical_bank=ae.astype(float).tolist()))
    Taylor=[]
    for sign in (-1,1):
        first=next(t for t in target_trials if t['sign']==sign and t['epsilon']==.001);second=next(t for t in target_trials if t['sign']==sign and t['epsilon']==.0003);order=float(np.log(LD(second['remainder_J'])/LD(first['remainder_J']))/np.log(LD('.0003')/LD('.001'))) if first['remainder_J']>0 and second['remainder_J']>0 else None;Taylor.append(dict(sign=sign,order=order,minimum_order=criteria['minimum_Taylor_order'],passed=order is not None and order>=criteria['minimum_Taylor_order']))
    taylor_pass=next(t['passed'] for t in Taylor if t['sign']==1);positive=next(t for t in target_trials if t['sign']==1 and t['epsilon']==.001);prediction_pass=positive['prediction_error_fraction']<=criteria['maximum_prediction_error_fraction'];reverse_admitted=bool(all_pass and taylor_pass and prediction_pass);check(result['physical_pairs']==481 and reused==0,'all481V10physical pair reconstructions')
    result.update(status='verified',candidate_forward_products_admitted=bool(all_pass),candidate_positive_Taylor_gate_passed=bool(taylor_pass),candidate_prediction_gate_passed=bool(prediction_pass),candidate_segmented_reverse_admitted=reverse_admitted,feature_group_checks=90,cumulative_allocation_checks=48,new_physical_pairs=481,reused_reference_pairs=0,total_physical_pair_reconstructions=481,FD=entries,baseline_cumulative_allocation_J=baseline_window.astype(float).tolist(),baseline_physical_work_decimal=str(baseline_window[5]),cumulative_allocation_Jacobian_per_initial_physical_bank=allocation.astype(float).tolist(),FD_windows=windows_saved,Taylor_trials=target_trials,Taylor_orders=Taylor,decision='Forward/physical/Taylor gates pass; admit bounded two-segment complete checkpoint test only.' if reverse_admitted else 'Retain passing forward/physical claims separately from any failed Taylor/prediction gate. Do not run reverse or adopt the candidate; localize the failed scientific gate.')
try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,scope='V10constant-salt arithmetic, fixed16prefix/21coarse schedule, same initial3funding variables and original groupedFD/allocation/minimum1.8positive physical_work_JTaylor thresholds. All constant-salt and zero-tangent invariants independently checked.32prefix paired-time screen retained separately; no scheme/time/range/global adoption.')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','candidate_forward_products_admitted','candidate_positive_Taylor_gate_passed','candidate_segmented_reverse_admitted','physical_pairs','Taylor_orders','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
