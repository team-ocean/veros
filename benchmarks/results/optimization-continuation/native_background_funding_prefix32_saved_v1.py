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
SP=B/'native-background-funding-prefix32-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-funding-prefix32-saved-v1.json'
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
    checked(SPEC['producer']);raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());checked(raw['producer']);check(raw['status']=='measured' and raw['stage']=='complete' and raw['native_evaluations']==106 and raw['AD_calls']==0,'complete thirty-two-prefix matched pair');check(all(x['passed'] for x in raw['checks']),'producer prerequisites');check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean resource guard')
    for n in ('policy','primitive','simulation_helper','carry_helper'):checked(primary[n])
    for item in primary['native_sources']:checked(item)
    resolution=json.loads(checked(primary['fine_verification']).read_text());two=json.loads(checked(primary['two_prefix_verification']).read_text());check(resolution['status']=='verified' and two['status']=='verified' and two['classification']=='initial_interval_timing_dominates_at_tested_tolerance','independent two-prefix and coarse effects admitted');four=json.loads(checked(primary['previous_refinement_verification']).read_text());check(four['status']=='verified','verified four-prefix reference');criteria=json.loads(checked(SPEC['finite_criteria_source']).read_text())['finite_trial_criteria'];check(criteria['maximum_prediction_error_fraction']==.1 and criteria['maximum_numerical_error_fraction']==.01,'original scientific thresholds')
    proof=json.loads(checked(primary['primal_verification']).read_text());native=json.loads(checked(proof['parent']).read_text());native_spec=json.loads(checked(native['specification']).read_text());canonical=next(c for c in native['cases'] if c['label']=='limited-heating')
    calibration=json.loads(checked(native_spec['spectral_oracle_verification']).read_text());cal=json.loads(checked(calibration['specification']).read_text());solver=dict(np=np,LD=LD);functions(cal['solver_helper'],{'matrix','solve','shear_source'},solver);functions(cal['column_helper'],{'bank_flux'},solver);constants={}
    for node in ast.parse(checked(cal['eos']).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),'frozen-EOS','eval'),{},constants)
    transform=json.loads(checked(SPEC['physical_helper_transform']).read_text());text=checked(transform['variant']).read_text()
    for edit in reversed(transform['changes']):check(text.count(edit['variant'])==1,'declared physical-oracle edit');text=text.replace(edit['variant'],edit['original'])
    check(text==checked(transform['original']).read_text(),'all other physical audit equations unchanged')
    physics=dict(np=np,LD=LD,check=check,brentq=brentq,spectral_reference=spectral_reference);functions(transform['variant'],{'audit_pair'},physics)
    base=read(canonical['initial']);settings=raw['settings'];prefix=raw['prefix_settings'];expected=dict(settings);expected.update(dt_mom=.439453125,dt_tracer=.439453125,runlen=.439453125);check(prefix==expected and settings==native['settings'],'only declared initial timestep differs');rho=LD(settings['rho_0']);width=base['dzw'].astype(LD).copy();width[-1]/=2;wv=base['area_t'][2:4,2:4].astype(LD)[...,None]*width;totals=[];pair_metrics=[]
    for index,row in enumerate(raw['trajectories']):
        a=read(row['initial']);point=np.array([1.,1.,1.+.001*index]);check(np.array_equal(point,row['point']) and all(np.array_equal(a[n],base[n]) for n in base if n!='research_background_energy'),'fixed original control family');funds=primary['background_reference']*np.broadcast_to(np.r_[point,0.],a['research_background_energy'].shape)*a['maskW'];check(np.array_equal(a['research_background_energy'],funds),'declared original initial funds');total=LD(0);metrics=[];first_factor=None
        for step,item in enumerate(row['states']):
            b=read(item);active_settings=prefix if step<32 else settings;trial=dict(label='ample-prefix32' if step<4 else 'limited-prefix32',background_pattern=a['research_background_energy'][2,2].tolist(),surface_temperature_flux=float(a['forc_temp_surface'][2,2]));metric=physics['audit_pair'](a,b,active_settings,trial,primary['physical_criteria'],solver,constants);check(metric['active_background_interfaces']==([] if step<4 else [2]*4),'same unique active background interface');t0,t1=int(a['tau']),int(b['tau']);nmid=.5*(a['Nsqr'][2:4,2:4,:3,t0].astype(LD)+b['Nsqr'][2:4,2:4,:3,t1].astype(LD));work=LD(active_settings['dt_mom'])*rho*np.sum(b['kappaM'][2:4,2:4,:3].astype(LD)*nmid*wv[...,:3]);check(np.isclose(work,metric['physical_work_J'],rtol=500*np.finfo(float).eps,atol=0),'independent physical work contraction');total+=work;metrics.append(metric);result['physical_pairs']+=1
            if step==0:first_factor=metric['selected_factor']
            if step<4:check(metric['selected_factor']==1,'predicted first four fully funded branches')
            if step==31:
                check(float(b['time'])==14.0625 and int(b['itt'])==32,'initial interval clock');transition=read(row['transition']);check(transition.keys()==b.keys() and all(np.array_equal(transition[n],b[n]) for n in b),'exact complete150field transition')
            a=b
        check(len(metrics)==53 and float(a['time'])==309.375 and int(a['itt'])==53,'complete matched physical horizon');totals.append(total);pair_metrics.append(dict(label=row['label'],physical_work_J=float(total),initial_background_factor=first_factor,maximum_physical_bank_relative_error=max(m['maximum_physical_bank_relative_error'] for m in metrics),maximum_background_bank_relative_error=max(m['maximum_background_bank_relative_error'] for m in metrics),energy_residual_J=sum(m['energy_residual_J'] for m in metrics)))
    effect=totals[1]-totals[0];coarse=LD(resolution['coarse_physical_work_change_J']);previous=LD(four['sixteen_prefix_effect_J']);predicted=LD(resolution['predicted_physical_work_change_J']);gap=effect-previous;old_gap=LD(four['eight_to_sixteen_change_J']);threshold=LD('.01')*abs(predicted);ratio=abs(gap/old_gap);order=-np.log2(ratio) if gap*old_gap>0 and 0<ratio<1 else None;paired=abs(gap)<=threshold
    check(result['physical_pairs']==106,'all106new physical pairs independently reconstructed');result.update(status='verified',coarse_effect_J=float(coarse),sixteen_prefix_effect_J=float(previous),thirtytwo_prefix_effect_J=float(effect),sixteen_to_thirtytwo_change_J=float(gap),sixteen_to_thirtytwo_fraction_of_prediction=float(abs(gap/predicted)),threshold_J=float(threshold),sixteen_prefix_resolution_pass=bool(paired),coarse_prediction_error_for_thirtytwo_prefix_fraction=float(abs(effect-predicted)/abs(predicted)),observed_gap_ratio=float(ratio),observed_order=float(order) if order is not None else None,geometric_remaining_error_estimate_at_thirtytwo_J=float(abs(gap)*ratio/(1-ratio)) if order is not None else None,eight_to_thirtytwo_fraction_of_prediction=float(abs(effect-LD(four['eight_prefix_effect_J']))/abs(predicted)),physics=pair_metrics,finite_point_admitted=False,decision='Sixteen initial substeps pass this paired discriminator only; still require a finer reference and all original finite/Taylor/time gates.' if paired else 'Sixteen initial substeps remain time-sensitive beyond original1percent screen. Use measured convergence and predicted branch change to choose the next discriminating first-interval test; do not extend the horizon or admit a scheme.')
try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,scope='Original physical_work_J target, original+0.001point, first-interval16to32refinement and unchanged coarse remainder. First four fully funded branches explicitly checked. Inferred order spans a branch transition and is descriptive only, not a certified error bound.')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','thirtytwo_prefix_effect_J','sixteen_to_thirtytwo_fraction_of_prediction','eight_to_thirtytwo_fraction_of_prediction','observed_order','physical_pairs','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
