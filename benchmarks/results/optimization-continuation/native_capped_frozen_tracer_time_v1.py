"""Saved-input diagnostic of the transport/mixing ordering at frozen coefficients."""
from pathlib import Path
import ast
import hashlib
import json
import time
import traceback
import numpy as np
from capped_saved_state_reference_v1 import from_snapshot

B=Path(__file__).resolve().parent
SP=B/'native-capped-frozen-tracer-time-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-capped-frozen-tracer-time-v1-cpu'
OUT.mkdir(exist_ok=False)
START=time.perf_counter()
L=np.longdouble
report=dict(status='running',checks=[],native_evaluations=0,AD_calls=0,reference_ODE_integrations=0,cases=[])
def ref(p):
    p=Path(p)
    return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):
    assert ref(v['path'])==v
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
def tracer(a,s,k):
    data=from_snapshot(a,s)
    h,d=data['h'],data['d']
    extra=np.r_[np.full(3,2e-5),0.]
    temp=cn(data['pre']['temp'],k+extra,h,d,s['dt_mom'],data['forcing']['temp'])
    offset=data['pre']['salt'][:,:1]
    salt=cn(data['pre']['salt']-offset,k+extra,h,d,s['dt_mom'],data['forcing']['salt'])+offset
    n=s['grav']*(1.67e-4*np.diff(temp,axis=-1)-.78e-3*np.diff(salt,axis=-1))/d[:-1]
    n=np.concatenate((n,n[:,-1:]),axis=-1)
    nmid=.5*(data['npre']+n)
    return dict(temp=temp,salt=salt,nmid=nmid,data=data)

try:
    checked(SPEC['producer'])
    native=json.loads(checked(SPEC['startup_native']).read_text())
    verification=json.loads(checked(SPEC['startup_verification']).read_text())
    check(native['status']=='measured' and verification['status']=='verified' and not verification['paired_time_screen_passed'],'consistent-startup response failure verified')
    for item in SPEC['sources']:checked(item)
    p=checked(SPEC['cn_helper']);node=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='cn');exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),globals())
    differences=[]
    for case in native['cases']:
        raw=json.loads(checked(case['coarse'][0]['native']).read_text());a,b=read(raw['initial']),read(raw['endpoint']);s=raw['settings'];r=(slice(2,-2),slice(2,-2));tau,tm=int(a['tau']),int(a['taum1']);k=b['kappaM'][r].reshape(-1,4)
        coarse=tracer(a,s,k)
        check(all(np.allclose(coarse[n].reshape(64,2,4),b[n][r][...,int(b['tau'])],rtol=1e-12,atol=1e-11) for n in ('temp','salt')),'frozen coarse tracer map reproduces actual CN fields')
        fine_settings=dict(s,dt_mom=s['dt_mom']/2,dt_tracer=s['dt_tracer']/2)
        first=tracer(a,fine_settings,k)
        next_a={n:v.copy() for n,v in a.items()}
        for name in ('temp','salt'):
            next_a[name][r][...,tau]=first[name].reshape(64,2,4)
            next_a[name][:2]=next_a[name][-4:-2]
            next_a[name][-2:]=next_a[name][2:4]
            # Euler first step: difference is the recorded current advective tendency times h.
            tendency=(first['data']['pre'][name]-first['data'][name])/fine_settings['dt_tracer']
            next_a['d'+name][r][...,tm]=tendency.reshape(64,2,4)
        second=tracer(next_a,dict(fine_settings,AB_eps=.1),k)
        width=a['dzw'].astype(L).copy();width[-1]/=2;weights=L(s['rho_0'])*a['area_t'][r].astype(L)[...,None]*width
        def work(point,dt):
            n=point['nmid'].astype(L).reshape(64,2,4).copy();n[...,-1]=0
            return L(dt)*np.sum(k.reshape(64,2,4).astype(L)*n*weights)
        cw=work(coarse,s['dt_mom']);fw=work(first,fine_settings['dt_mom'])+work(second,fine_settings['dt_mom']);difference=fw-cw;differences.append(difference)
        recorded=json.loads(checked(case['coarse'][0]['audit']).read_text())
        check(abs(cw-L(recorded['mixing_work_J']))<=L('.01'),'frozen coarse work reproduces independent physical point within .01J')
        path=OUT/('control-'+str(case['control'])+'.npz');np.savez_compressed(path,k=k,coarse_temp=coarse['temp'],coarse_salt=coarse['salt'],coarse_nmid=coarse['nmid'],first_temp=first['temp'],first_salt=first['salt'],first_nmid=first['nmid'],second_temp=second['temp'],second_salt=second['salt'],second_nmid=second['nmid'])
        report['cases'].append(dict(control=case['control'],captured_inputs=case['coarse'][0]['native'],frozen_coarse_work_J=float(cw),frozen_fine_work_J=float(fw),frozen_time_difference_J=float(difference),fields=ref(path)));save()
    predicted=differences[1]-differences[0]
    actual=L(verification['response_decomposition']['stratification_term_J'])
    error=predicted-actual
    report.update(status='verified',stage='complete',frozen_tracer_prediction_J=float(predicted),actual_stratification_component_J=float(actual),prediction_error_J=float(error),original_effect_error_allowance_J=SPEC['effect_shift_limit_J'],frozen_tracer_explanation_supported=bool(abs(error)<=L(SPEC['effect_shift_limit_J'])),scope='Independent frozen-initial velocity and frozen coarse-viscosity tracer submodel. Euler startup then original AB history, with the same central advection, CN mixing, forcing and original time horizon. It predicts only the stratification component of the failed time screen. No evolving coefficient/energy/momentum response, physical bank/root, total response, derivative or continuum certificate follows.')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
finally:
    report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','frozen_tracer_prediction_J','actual_stratification_component_J','prediction_error_J','frozen_tracer_explanation_supported','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
