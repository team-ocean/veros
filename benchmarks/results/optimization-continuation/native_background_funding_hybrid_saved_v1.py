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
SP=B/'native-background-funding-hybrid-saved-v1-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-funding-hybrid-saved-v1.json'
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
    checked(SPEC['producer']);raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());checked(raw['producer']);check(raw['status']=='measured' and raw['stage']=='complete' and raw['native_evaluations']==42 and raw['AD_calls']==0,'complete matched42step hybrid pair');check(all(x['passed'] for x in raw['checks']),'producer prerequisites');check(list(json.loads(checked(SPEC['parent_guard']).read_text()))==['resource_budget'],'clean resource guard')
    for n in ('policy','primitive','simulation_helper','carry_helper'):checked(primary[n])
    for item in primary['native_sources']:checked(item)
    fine=json.loads(checked(primary['fine_report']).read_text());resolution=json.loads(checked(primary['fine_verification']).read_text());check(resolution['status']=='verified' and resolution['physical_pairs']==88 and resolution['parent']==primary['fine_report'],'fine prefix and effects independently verified');budget=json.loads(checked(primary['budget_decomposition']).read_text());check(budget['status']=='verified','signed budget decomposition admitted')
    proof=json.loads(checked(primary['primal_verification']).read_text());native=json.loads(checked(proof['parent']).read_text());native_spec=json.loads(checked(native['specification']).read_text())
    calibration=json.loads(checked(native_spec['spectral_oracle_verification']).read_text());cal=json.loads(checked(calibration['specification']).read_text());solver=dict(np=np,LD=LD);functions(cal['solver_helper'],{'matrix','solve','shear_source'},solver);functions(cal['column_helper'],{'bank_flux'},solver);constants={}
    for node in ast.parse(checked(cal['eos']).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),'frozen-EOS','eval'),{},constants)
    transform=json.loads(checked(SPEC['physical_helper_transform']).read_text());text=checked(transform['variant']).read_text()
    for edit in reversed(transform['changes']):check(text.count(edit['variant'])==1,'declared physical-oracle edit');text=text.replace(edit['variant'],edit['original'])
    check(text==checked(transform['original']).read_text(),'all other physical audit equations unchanged')
    physics=dict(np=np,LD=LD,check=check,brentq=brentq,spectral_reference=spectral_reference);functions(transform['variant'],{'audit_pair'},physics)
    settings=raw['settings'];rho=LD(settings['rho_0']);base=read(fine['trajectories'][0]['initial']);width=base['dzw'].astype(LD).copy();width[-1]/=2;wv=base['area_t'][2:4,2:4].astype(LD)[...,None]*width
    def work(a,b,dt):
        t0,t1=int(a['tau']),int(b['tau']);nmid=.5*(a['Nsqr'][2:4,2:4,:3,t0].astype(LD)+b['Nsqr'][2:4,2:4,:3,t1].astype(LD));return LD(dt)*rho*np.sum(b['kappaM'][2:4,2:4,:3].astype(LD)*nmid*wv[...,:3])
    totals=[];phys=[]
    for source,row in zip(fine['trajectories'],raw['trajectories'],strict=True):
        total=LD(0);a=read(source['initial'])
        for item in source['states'][:2]:b=read(item);total+=work(a,b,fine['settings']['dt_mom']);a=b
        start=read(row['initial']);check(start.keys()==a.keys() and len(a)==150 and all(np.array_equal(start[n],a[n]) for n in a),'exact fine first-interval150field carry');check(float(start['time'])==14.0625 and int(start['itt'])==2,'matched prefix clock');metrics=[]
        for item in row['states']:
            b=read(item);trial=dict(label='limited-hybrid',background_pattern=a['research_background_energy'][2,2].tolist(),surface_temperature_flux=float(a['forc_temp_surface'][2,2]));metric=physics['audit_pair'](a,b,settings,trial,primary['physical_criteria'],solver,constants);check(metric['active_background_interfaces']==[2]*4,'same unique active bank');total+=work(a,b,settings['dt_mom']);metrics.append(metric);result['physical_pairs']+=1;a=b
        check(len(metrics)==21 and float(a['time'])==309.375 and int(a['itt'])==23,'complete hybrid horizon');totals.append(total);phys.append(dict(label=row['label'],hybrid_total_physical_work_J=float(total),maximum_physical_bank_relative_error=max(m['maximum_physical_bank_relative_error'] for m in metrics),maximum_background_bank_relative_error=max(m['maximum_background_bank_relative_error'] for m in metrics),remainder_energy_residual_J=sum(m['energy_residual_J'] for m in metrics)))
    effect=totals[1]-totals[0];coarse=LD(resolution['coarse_physical_work_change_J']);fine_effect=LD(resolution['half_timestep_physical_work_change_J']);prediction=LD(resolution['predicted_physical_work_change_J']);threshold=LD('.01')*abs(prediction);initial=effect-coarse;later=fine_effect-effect
    if abs(effect-fine_effect)<=threshold:classification='initial_interval_timing_dominates_at_tested_tolerance'
    elif abs(effect-coarse)<=threshold:classification='later_integration_dominates_at_tested_tolerance'
    else:classification='mixed_initial_and_later_effects'
    check(result['physical_pairs']==42 and abs(initial+later-(fine_effect-coarse))<LD('1e-8'),'all42physical pairs and signed causal path closure');result.update(status='verified',classification=classification,coarse_effect_J=float(coarse),fine_effect_J=float(fine_effect),hybrid_effect_J=float(effect),initial_interval_contribution_J=float(initial),later_integration_contribution_J=float(later),threshold_J=float(threshold),hybrid_distance_from_coarse_J=float(abs(effect-coarse)),hybrid_distance_from_fine_J=float(abs(effect-fine_effect)),hybrid_physics=phys,finite_point_admitted=False,decision='Classify only this tested matched-time intervention. It separates initial interval from later integration along this path; it does not establish a unique interaction-free attribution or supply a finest-time reference/adopted scheme.')
try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,scope='Two fine first-interval steps reused, then21coarse steps on both original funding points. Whole physical_work_J effect at309.375s. Causal diagnostic only, all original criteria and failures preserved.')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','classification','hybrid_effect_J','initial_interval_contribution_J','later_integration_contribution_J','physical_pairs','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
