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
SP=B/'native-background-constant-salt-probe-saved-v2-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'native-background-constant-salt-probe-saved-v2.json'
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
    checked(SPEC['producer']);raw=json.loads(checked(SPEC['parent']).read_text());primary=json.loads(checked(raw['specification']).read_text());checked(raw['producer']);unit=json.loads(checked(SPEC['operator_result']).read_text());checked(unit['producer']);checked(unit['specification']);check(raw['status']=='failed' and raw['stage']=='ordinary-JVP-step-3' and 'tangent dtype bool instead' in raw['error'] and raw['native_evaluations']==21 and raw['AD_calls']==3 and raw['control_AD_calls']==1 and unit['status']=='measured' and unit['native_steps']==0 and unit['operator_calls']==1 and unit['operator_AD_calls']==1 and unit['settings']==raw['settings'],'complete native probe with isolated operator-harness repair');check(all(x['passed'] for x in raw['checks']),'producer checks');guard=json.loads(checked(SPEC['parent_guard']).read_text());check(guard['status']=='error' and guard['returncode']==1 and list(json.loads(checked(SPEC['operator_guard']).read_text()))==['resource_budget'],'only retained operator type failure; repaired operator terminal clean')
    for n in ('policy','primitive','simulation_helper','carry_helper'):checked(primary[n])
    for item in primary['native_sources']:checked(item)
    change=json.loads(checked(primary['source_change']).read_text());text=checked(change['variant']).read_text()
    for edit in reversed(change['changes']):check(text.count(edit['variant'])==1,'exact declared salt arithmetic edit');text=text.replace(edit['variant'],edit['original'])
    check(text==checked(change['original']).read_text(),'all other physics root and derivative equations unchanged')
    previous=json.loads(checked(primary['candidate_report']).read_text());previous_proof=json.loads(checked(primary['candidate_verification']).read_text());check(previous_proof['status']=='verified' and previous_proof['candidate_forward_products_admitted'] and not previous_proof['candidate_positive_Taylor_gate_passed'],'old full candidate and Taylor failure bound')
    proof=json.loads(checked(primary['primal_verification']).read_text());native=json.loads(checked(proof['parent']).read_text());native_spec=json.loads(checked(native['specification']).read_text());canonical=next(c for c in native['cases'] if c['label']=='limited-heating')
    calibration=json.loads(checked(native_spec['spectral_oracle_verification']).read_text());cal=json.loads(checked(calibration['specification']).read_text());solver=dict(np=np,LD=LD);functions(cal['solver_helper'],{'matrix','solve','shear_source'},solver);functions(cal['column_helper'],{'bank_flux'},solver);constants={}
    for node in ast.parse(checked(cal['eos']).read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):constants[node.targets[0].id]=eval(compile(ast.Expression(node.value),'frozen-EOS','eval'),{},constants)
    transform=json.loads(checked(SPEC['physical_helper_transform']).read_text());text=checked(transform['variant']).read_text()
    for edit in reversed(transform['changes']):check(text.count(edit['variant'])==1,'declared physical-oracle edit');text=text.replace(edit['variant'],edit['original'])
    check(text==checked(transform['original']).read_text(),'all other physical audit equations unchanged')
    physics=dict(np=np,LD=LD,check=check,brentq=brentq,spectral_reference=spectral_reference);functions(transform['variant'],{'audit_pair'},physics)
    base=read(canonical['initial']);settings=raw['settings'];check(settings==previous['prefix_settings'],'same fine timestep and physical settings');rho=LD(settings['rho_0']);g=LD(settings['grav']);bt=LD(constants['betaT']);bs=LD(constants['betaS']);width=base['dzw'].astype(LD).copy();width[-1]/=2;wv=base['area_t'][2:4,2:4].astype(LD)[...,None]*width
    for row in raw['trajectories']:
        a=read(row['initial']);z=np.asarray(row['point']);check(a.keys()==base.keys() and all(np.array_equal(a[n],base[n]) for n in base if n!='research_background_energy'),'only funds input changed');expected=primary['background_reference']*np.broadcast_to(np.r_[z,0.],a['research_background_energy'].shape)*a['maskW'];check(np.array_equal(a['research_background_energy'],expected),'exact linear initial-funding map')
        for step,item in enumerate(row['states']):
            b=read(item);trial=dict(label='ample-salt' if step<2 else 'limited-salt',background_pattern=a['research_background_energy'][2,2].tolist(),surface_temperature_flux=float(a['forc_temp_surface'][2,2]));metric=physics['audit_pair'](a,b,settings,trial,primary['physical_criteria'],solver,constants);check(metric['active_background_interfaces']==([] if step<2 else [2]*4),'same expected ample and limiting branches');check(np.all(b['salt'][2:4,2:4,:,int(b['tau'])]==35),'exact constant salt invariant');result['physical_pairs']+=1;a=b
        check(len(row['states'])==3 and float(a['time'])==2.63671875,'three-step mechanism horizon')
    baseline=raw['trajectories'][0];floating={n for n,v in base.items() if np.issubdtype(v.dtype,np.floating)};last_tangent=None
    for step,item in enumerate(raw['tangent_steps']):
        state=read(item['state']);expected=read(baseline['states'][step]);check(state.keys()==expected.keys() and all(np.array_equal(state[n],expected[n]) for n in expected),'exact ordinary tangent-trajectory replay');d=read(item['tangent']);check(d.keys()==floating and all(np.isfinite(v).all() for v in d.values()),'complete finite floating tangent');check(np.all(d['salt'][2:4,2:4,:,int(state['tau'])]==0),'exact zero salt funding tangent');last_tangent=d
    profile=read(unit['nonconstant_profile']);check(np.array_equal(profile['kappa'],read(raw['trajectories'][0]['states'][-1])['kappaH']) and np.array_equal(profile['mask'],base['maskT']),'operator input coefficient and geometry bound to native probe');dt=LD(settings['dt_mom']);matrix=solver['matrix'];solve=solver['solve'];h=profile['dzt'].astype(LD);w=profile['dzw'].astype(LD)
    for i in range(2,4):
        for j in range(2,4):
            old=profile['old'][i,j].astype(LD);m=matrix(profile['kappa'][i,j].astype(LD),h,w,dt/2);expected=solve(m,2*old-m@old);check(np.allclose(profile['actual'][i,j],expected,rtol=primary['physical_criteria']['native_equation_rtol'],atol=primary['physical_criteria']['native_equation_atol']),'independent denseCN nonconstant salt profile');check(abs(np.sum((profile['actual'][i,j].astype(LD)-old)*h))<=LD('1e-12')*abs(np.sum(old*h)),'closed nonconstant-profile inventory')
    check(np.array_equal(profile['shift_tangent'],profile['mask']),'exact constant-shift derivative for nonconstant profile')
    comparisons=[]
    for epsilon in primary['FD_scales']:
        new_states={sign:read(next(r for r in raw['trajectories'] if np.isclose(r['point'][2],1+sign*epsilon,rtol=0,atol=1e-15))['states'][-1]) for sign in (-1,1)};old_states={sign:read(next(r for r in previous['FD_trajectories'] if r['direction']==2 and r['epsilon']==epsilon and r['sign']==sign)['states'][2]) for sign in (-1,1)};old_d=read(previous['streamed_products'][2]['steps'][2]['tangent']);new_b=read(baseline['states'][-1]);old_b=read(previous['baseline']['states'][2]);sl=(slice(2,4),slice(2,4),slice(0,3),int(new_b['tau']));old_sl=(slice(2,4),slice(2,4),slice(0,3),int(old_b['tau']))
        new_fd=(new_states[1]['Nsqr'][sl].astype(LD)-new_states[-1]['Nsqr'][sl].astype(LD))/(2*LD(epsilon));old_fd=(old_states[1]['Nsqr'][old_sl].astype(LD)-old_states[-1]['Nsqr'][old_sl].astype(LD))/(2*LD(epsilon));new_error=np.linalg.norm(new_fd-last_tangent['Nsqr'][sl].astype(LD));old_error=np.linalg.norm(old_fd-old_d['Nsqr'][old_sl].astype(LD));new_norm=np.linalg.norm(last_tangent['Nsqr'][sl].astype(LD));old_norm=np.linalg.norm(old_d['Nsqr'][old_sl].astype(LD));comparisons.append(dict(epsilon=epsilon,new_Nsqr_absolute_slope_error=float(new_error),old_Nsqr_absolute_slope_error=float(old_error),new_relative_error=float(new_error/new_norm),old_relative_error=float(old_error/old_norm),absolute_error_reduction=float(old_error/new_error) if new_error else None))
    check(result['physical_pairs']==15,'all15new physical pairs');result.update(status='verified',constant_salt_arithmetic_mechanism_admitted=True,constant_salt_exact=True,constant_salt_funding_tangent_exact_zero=True,nonconstant_dense_CN_and_shift_derivative_pass=True,buoyancy_slope_comparison=comparisons,full37step_candidate_admitted=False,original_Taylor_failure_preserved=True,decision='Admit only the constant-salt arithmetic mechanism on tested three-step rays and independent nonconstant-profile operator check. Full candidate, original Taylor and segmented reverse remain unverified under V10; preserve V9failure.')
try:
    run()
except Exception:
    result.update(status='failed',error=traceback.format_exc())
finally:
    result.update(producer=ref(__file__),specification=ref(SP),parent=SPEC['parent'],seconds=time.perf_counter()-START,scope='V10salt-only arithmetic variant, same CN equation on original fullywet/dry research tile;15native physical pairs,3complete tangent steps and nonconstant-profile dense/reference-shift checks. No core/default/physical model or full37step admission.')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({n:result.get(n) for n in ('status','constant_salt_arithmetic_mechanism_admitted','physical_pairs','buoyancy_slope_comparison','seconds','error')}))
if result['status']!='verified':raise SystemExit(1)
