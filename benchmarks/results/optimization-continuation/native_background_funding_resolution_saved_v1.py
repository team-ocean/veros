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
SP=B/'native-background-funding-resolution-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-funding-resolution-saved-v1.json'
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
    checked(SPEC['producer']);raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());checked(raw['producer']);check(raw['status']=='measured' and raw['stage']=='complete' and raw['native_evaluations']==88 and raw['AD_calls']==0,'complete44step fine matched pair');check(all(x['passed'] for x in raw['checks']),'producer prerequisites');check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean resource guard')
    for n in ('policy','primitive','simulation_helper','carry_helper'):checked(primary[n])
    for item in primary['native_sources']:checked(item)
    history=json.loads(checked(primary['history_report']).read_text());forward=json.loads(checked(primary['history_forward_verification']).read_text());reverse=json.loads(checked(primary['history_verification']).read_text());check(forward['status']=='verified' and forward['forward_original_funding_products_admitted'] and reverse['status']=='verified' and reverse['full_history_funding_products_admitted'],'validated coarse full history products')
    criteria=json.loads(checked(primary['finite_criteria_source']).read_text())['finite_trial_criteria'];check(criteria['maximum_prediction_error_fraction']==.1 and criteria['maximum_numerical_error_fraction']==.01,'original prediction and numerical effect criteria')
    proof=json.loads(checked(primary['primal_verification']).read_text());native=json.loads(checked(proof['parent']).read_text());native_spec=json.loads(checked(native['specification']).read_text())
    calibration=json.loads(checked(native_spec['spectral_oracle_verification']).read_text());cal=json.loads(checked(calibration['specification']).read_text());solver=dict(np=np,LD=LD);functions(cal['solver_helper'],{'matrix','solve','shear_source'},solver);functions(cal['column_helper'],{'bank_flux'},solver);constants={}
    for node in ast.parse(checked(cal['eos']).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),'frozen-EOS','eval'),{},constants)
    transform=json.loads(checked(SPEC['physical_helper_transform']).read_text());text=checked(transform['variant']).read_text()
    for edit in reversed(transform['changes']):check(text.count(edit['variant'])==1,'declared physical-oracle edit');text=text.replace(edit['variant'],edit['original'])
    check(text==checked(transform['original']).read_text(),'all other physical audit equations unchanged')
    physics=dict(np=np,LD=LD,check=check,brentq=brentq,spectral_reference=spectral_reference);functions(transform['variant'],{'audit_pair'},physics)
    settings=raw['settings'];rho=LD(settings['rho_0']);base=read(history['baseline']['initial']);width=base['dzw'].astype(LD).copy();width[-1]/=2;wv=base['area_t'][2:4,2:4].astype(LD)[...,None]*width
    def direct_work(a,b,dt):
        t0,t1=int(a['tau']),int(b['tau']);nmid=.5*(a['Nsqr'][2:4,2:4,:3,t0].astype(LD)+b['Nsqr'][2:4,2:4,:3,t1].astype(LD));return LD(dt)*rho*np.sum(b['kappaM'][2:4,2:4,:3].astype(LD)*nmid*wv[...,:3])
    coarse_rows=[history['baseline'],next(x for x in history['FD_trajectories'] if x['direction']==2 and x['epsilon']==primary['funding_increment'] and x['sign']==1)];coarse_work=[];fine_work=[];fine_metrics=[]
    for index,row in enumerate(coarse_rows):
        a=read(row['initial']);total=LD(0)
        for item in row['states']:
            b=read(item);total+=direct_work(a,b,history['settings']['dt_mom']);a=b
        coarse_work.append(total)
    for index,row in enumerate(raw['trajectories']):
        a=read(row['initial']);coarse_a=read(coarse_rows[index]['initial']);check(a.keys()==coarse_a.keys() and all(np.array_equal(a[n],coarse_a[n]) for n in a),'exact150field matched initial state');total=LD(0);metrics=[]
        for item in row['states']:
            b=read(item);trial=dict(label='limited-resolution',background_pattern=a['research_background_energy'][2,2].tolist(),surface_temperature_flux=float(a['forc_temp_surface'][2,2]));metric=physics['audit_pair'](a,b,settings,trial,primary['physical_criteria'],solver,constants);check(metric['active_background_interfaces']==[2]*4,'same unique active bank');work=direct_work(a,b,settings['dt_mom']);check(np.isclose(work,metric['physical_work_J'],rtol=500*np.finfo(float).eps,atol=0),'independent physical work contraction');total+=work;metrics.append(metric);result['physical_pairs']+=1;a=b
        check(len(metrics)==44 and float(a['time'])==309.375,'matched44step horizon');fine_work.append(total);fine_metrics.append(dict(label=row['label'],physical_work_J=float(total),energy_residual_J=sum(m['energy_residual_J'] for m in metrics),maximum_physical_bank_relative_error=max(m['maximum_physical_bank_relative_error'] for m in metrics),maximum_background_bank_relative_error=max(m['maximum_background_bank_relative_error'] for m in metrics)))
    old_local=json.loads(checked(json.loads(checked(history['specification']).read_text())['retained_baseline_local_verification']).read_text());initial=LD(old_local['cases'][0]['first_step_physics']['initial_TKE_J']);prediction=LD(primary['funding_increment'])*initial*LD(forward['cumulative_allocation_Jacobian_per_initial_physical_bank'][5][2]);coarse_effect=coarse_work[1]-coarse_work[0];fine_effect=fine_work[1]-fine_work[0];contamination=abs(fine_effect-coarse_effect)/abs(prediction);prediction_error=abs(coarse_effect-prediction)/abs(prediction);check(prediction!=0 and result['physical_pairs']==88,'nonzero predicted effect and all88physical pairs')
    result.update(status='verified',paired_time_resolution_pass=bool(contamination<=.01),coarse_prediction_pass=bool(prediction_error<=.1),predicted_physical_work_change_J=float(prediction),coarse_physical_work_change_J=float(coarse_effect),half_timestep_physical_work_change_J=float(fine_effect),coarse_prediction_error_fraction=float(prediction_error),paired_numerical_contamination_fraction_of_prediction=float(contamination),maximum_numerical_contamination_fraction=.01,coarse_physical_work_J=[float(x) for x in coarse_work],half_timestep_physical_work_J=[float(x) for x in fine_work],fine_physics=fine_metrics,finite_point_admitted=False,decision='First half-step discriminator passes; original finest-reference/time/Taylor/range gates still required for useful finite-point admission.' if contamination<=.01 else 'Paired time-resolution discriminator fails original1percent numerical-effect threshold. A correct coarse derivative does not admit this physical-mixing point. Localize the temporal effect before further funding optimization or horizon extension.')
try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,scope='Physical work is original target, distinct from direct background work. Matched original+0.001funding point at dt14.0625and7.03125s over309.375s. First refinement discriminator only, not a finest-reference or full finite-point gate.')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','paired_time_resolution_pass','coarse_prediction_pass','paired_numerical_contamination_fraction_of_prediction','physical_pairs','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
