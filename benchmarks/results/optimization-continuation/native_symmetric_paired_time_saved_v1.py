"""Independent arithmetic decision and symmetric work decomposition from saved states."""
from pathlib import Path
import hashlib
import json
import time
import traceback
import numpy as np

B=Path(__file__).resolve().parent
SP=B/'native-symmetric-paired-time-saved-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-symmetric-paired-time-saved-v1-cpu'
OUT.mkdir(exist_ok=False)
START=time.perf_counter()
L=np.longdouble
report=dict(status='running',checks=[],native_evaluations=0,AD_calls=0,reference_ODE_integrations=0)
def ref(p):
    p=Path(p)
    return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):
    assert ref(v['path'])==v,v['path']
    return Path(v['path'])
def read(v):
    with np.load(checked(v),allow_pickle=False) as z:
        return {n:z[n] for n in z.files}
def save():
    report['seconds']=time.perf_counter()-START
    (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(okay,name):
    report['checks'].append(dict(name=name,passed=bool(okay)))
    save()
    assert bool(okay),name
def state(entry):
    raw=json.loads(checked(entry).read_text())
    a,b=read(raw['initial']),read(raw['endpoint'])
    r=(slice(2,-2),slice(2,-2))
    width=a['dzw'].astype(L).copy()
    width[-1]/=2
    weights=L(raw['settings']['rho_0'])*a['area_t'][r].astype(L)[...,None]*width
    k=b['kappaM'][r].astype(L)
    n=b['research_capped_nmid'][r].astype(L).copy()
    n[...,-1]=0
    work=L(raw['settings']['dt_mom'])*np.sum(k*n*weights)
    return dict(raw=raw,a=a,b=b,k=k,n=n,weight=weights,work=work)

try:
    checked(SPEC['producer'])
    native=json.loads(checked(SPEC['native']).read_text())
    guard=json.loads(checked(SPEC['native_guard']).read_text())
    check(native['status']=='measured' and guard.get('returncode',0)==0 and native['native_evaluations']==5,'five new native intervals terminal and captured')
    coarse=[state(case['coarse'][0]['native']) for case in native['cases']]
    for case,c in zip(native['cases'],coarse):
        entry=case['coarse'][0];audit=json.loads(checked(entry['audit']).read_text());audit_spec=json.loads(checked(entry['audit_specification']).read_text())
        check(audit['status']=='verified' and audit['complete_native_capped_primal_verified'] and all(v['passed'] for v in audit['checks']),'both changed coarse intervals independently satisfy original physical criteria')
        check(audit_spec['native']==entry['native'] and audit['specification']==entry['audit_specification'],'coarse audit binds exact new physical interval')
        check(abs(c['work']-L(audit['mixing_work_J']))<=L('.01'),'new coarse work scalar matches independently integrated arrays')
    fine=[]
    summaries=[]
    for c,case in zip(coarse,native['cases']):
        steps=[state(step['native']) for step in case['fine']]
        fine.append(steps)
        check(all(np.array_equal(steps[0]['a'][name],c['a'][name]) for name in c['a']),'all176 coarse and fine initial fields bitwise equal')
        check(all(np.array_equal(steps[0]['b'][name],steps[1]['a'][name]) for name in steps[0]['b']),'all176 fields carried without reset')
        for half,(point,step) in enumerate(zip(steps,case['fine'])):
            audit=json.loads(checked(step['audit']).read_text())
            audit_spec=json.loads(checked(step['audit_specification']).read_text())
            check(audit['status']=='verified' and audit['complete_native_capped_primal_verified'] and all(v['passed'] for v in audit['checks']),'all original independent halfstep physical criteria verified')
            check(audit_spec['native']==step['native'] and audit['specification']==step['audit_specification'],'audit bound to exact captured interval')
            check(abs(point['work']-L(audit['mixing_work_J']))<=L('.01'),'independent longdouble physical work matches saved scalar within .01J')
            summaries.append(dict(control=case['control'],halfstep=half,work_J=float(point['work']),audit=step['audit'],global_energy_residual_J=audit['global_energy_residual_J'],original_global_bound_J=audit['original_global_recovery_bound_J']))
        check(float(steps[-1]['b']['time'])==SPEC['horizon_seconds'],'same original final physical time')
    coarse_effect=coarse[1]['work']-coarse[0]['work']
    fine_effect=sum(p['work'] for p in fine[1])-sum(p['work'] for p in fine[0])
    shift=fine_effect-coarse_effect
    limit=L(SPEC['effect_shift_limit_J'])
    check(abs(coarse_effect-L(native['coarse_effect_J']))<=L('.01'),'changed startup coarse response reproduced from full arrays')
    check(abs(fine_effect-L(native['fine_effect_J']))<=L('.01'),'fine response reproduced independently within .01J')
    check(bool(abs(shift)<=limit)==native['paired_time_screen_passed'],'independent original1percent decision agrees')
    contributions=[]
    for c,steps in zip(coarse,fine):
        dt=L(c['raw']['settings']['dt_mom'])/2
        # Exact symmetric product identity, not a causal intervention.
        k_term=sum(dt*np.sum((p['k']-c['k'])*(p['n']+c['n'])/2*c['weight']) for p in steps)
        n_term=sum(dt*np.sum((p['n']-c['n'])*(p['k']+c['k'])/2*c['weight']) for p in steps)
        direct=sum(p['work'] for p in steps)-c['work']
        check(abs(k_term+n_term-direct)<=L('.01'),'symmetric physical work decomposition reconstructs time difference')
        contributions.append(dict(control=c['raw'].get('control',1.),coefficient_term_J=float(k_term),stratification_term_J=float(n_term),direct_time_difference_J=float(direct)))
    response_components={key:contributions[1][key]-contributions[0][key] for key in ('coefficient_term_J','stratification_term_J','direct_time_difference_J')}
    check(abs(response_components['coefficient_term_J']+response_components['stratification_term_J']-float(shift))<=.01,'control-difference decomposition reconstructs failed response screen')
    # Show the actual initial AB startup and subsequent carried tendency, without changing it.
    histories=[]
    for c,steps in zip(coarse,fine):
        a=c['a'];tau,tm=int(a['tau']),int(a['taum1']);r=(slice(2,-2),slice(2,-2));first=steps[0]['b'];next_input=steps[1]['a']
        histories.append(dict(control=c['raw'].get('control',1.),initial_previous_temp_tendency_zero=bool(np.all(a['dtemp'][r][...,tm]==0)),initial_previous_momentum_tendency_zero=bool(np.all(a['du'][r][...,tm]==0)),first_actual_temp_tendency_max=float(np.max(abs(first['dtemp'][r][...,tau]))),second_previous_temp_tendency_exactly_first=bool(np.array_equal(next_input['dtemp'][r][...,int(next_input['taum1'])],first['dtemp'][r][...,tau]))))
    report.update(status='verified',stage='complete',paired_time_screen_passed=bool(abs(shift)<=limit),coarse_effect_J=float(coarse_effect),fine_effect_J=float(fine_effect),effect_shift_J=float(shift),original_effect_shift_limit_J=float(limit),effect_shift_fraction_of_frozen_prediction=float(abs(shift)/L(SPEC['frozen_prediction_J'])),per_interval=summaries,symmetric_decomposition=contributions,response_decomposition=response_components,actual_histories=histories,decision='The complete symmetric-tracer native map passes the original paired1%time-effect allowance with all physical audits and complete176-field carry verified. Original AB and Euler-startup failures remain retained. This paired screen is not a continuum-time bound or validation of the new map derivative.',decomposition_scope='Exact algebraic allocation between coefficient and stratification changes. Both are coupled outcomes; these terms do not establish a causal AB-startup mechanism. The recorded nonstationary startup histories motivate a separate bounded counterfactual only if it can distinguish startup from the coupled temporal scheme.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__),specification=ref(SP))
    save()
print(json.dumps({k:report.get(k) for k in ('status','paired_time_screen_passed','coarse_effect_J','fine_effect_J','effect_shift_J','effect_shift_fraction_of_frozen_prediction','response_decomposition','seconds','error')}))
if report['status']!='verified':
    raise SystemExit(1)
