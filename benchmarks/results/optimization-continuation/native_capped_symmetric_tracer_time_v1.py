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
SP=B/'native-capped-symmetric-tracer-time-v1-specification.json'
SPEC=json.loads(SP.read_text())
OUT=B/'native-capped-symmetric-tracer-time-v1-cpu'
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
    calibration=json.loads(checked(SPEC['frozen_ordering_reference']).read_text())
    check(calibration['status']=='verified' and calibration['frozen_tracer_explanation_supported'],'frozen tracer model predicts existing stratification discrepancy')
    native=json.loads(checked(SPEC['startup_native']).read_text())
    p=checked(SPEC['cn_helper']);node=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='cn');exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),globals())
    time_differences=[]
    for case in native['cases']:
        raw=json.loads(checked(case['coarse'][0]['native']).read_text());a,b=read(raw['initial']),read(raw['endpoint']);s=raw['settings'];r=(slice(2,-2),slice(2,-2));tau=int(a['tau']);shape=(64,2,4);h,d=a['dzt'],a['dzw'];width=d.astype(L).copy();width[-1]/=2;area=a['area_t'][r].astype(L);volume=area[...,None]*h.astype(L);wv=area[...,None]*width;rho=L(s['rho_0']);g=L(s['grav']);k=b['kappaM'][r].reshape(-1,4);coefficient=k+np.r_[np.full(3,2e-5),0.];u,v,w=(a[n][r][...,tau] for n in ('u','v','w'));dx=float(a['dxt'][2]);dy=float(a['dyt'][2]);forcing={n:a['forc_'+n+'_surface'][r].ravel() for n in ('temp','salt')}
        def advect(theta):
            theta=theta.reshape(shape);fx=.5*(theta+np.roll(theta,-1,axis=0))*u;fy=np.zeros((64,3,4));fy[:,1]=.5*(theta[:,0]+theta[:,1])*v[:,0];fz=np.zeros(shape);fz[...,:-1]=.5*(theta[...,:-1]+theta[...,1:])*w[...,:-1]
            return (-(fx-np.roll(fx,1,axis=0))/dx-(fy[:,1:]-fy[:,:-1])/dy-np.concatenate((fz[...,:1],np.diff(fz,axis=-1)),axis=-1)/h).reshape(-1,4)
        def rk2(theta,dt):
            return theta+dt*advect(theta+.5*dt*advect(theta))
        def stratification(temp,salt):
            n=s['grav']*(1.67e-4*np.diff(temp,axis=-1)-.78e-3*np.diff(salt,axis=-1))/d[:-1]
            return np.concatenate((n,n[:,-1:]),axis=-1)
        def step(incoming,dt):
            pre={n:rk2(incoming[n],dt/2) for n in ('temp','salt')}
            mixed={'temp':cn(pre['temp'],coefficient,h,d,dt,forcing['temp'])};offset=pre['salt'][:,:1];mixed['salt']=cn(pre['salt']-offset,coefficient,h,d,dt,forcing['salt'])+offset
            nmid=.5*(stratification(pre['temp'],pre['salt'])+stratification(mixed['temp'],mixed['salt']));check(np.all(nmid>0),'stable frozen symmetric midpoint stratification');nmid[:,-1]=0
            work=rho*L(dt)*np.sum(k.astype(L)*nmid.astype(L)*wv.reshape(-1,4))
            total_work=rho*L(dt)*np.sum(coefficient.astype(L)*nmid.astype(L)*wv.reshape(-1,4));z=a['zt'].astype(L);pe=rho*g*np.sum((-L(1.67e-4)*(mixed['temp'].astype(L)-pre['temp'].astype(L))+L(.78e-3)*(mixed['salt'].astype(L)-pre['salt'].astype(L)))*volume.reshape(-1,4)*z);boundary=-rho*g*L(1.67e-4)*z[-1]*L(dt)*np.sum(forcing['temp'].astype(L)*area.ravel());check(abs(pe-boundary-total_work)<=L(SPEC['PE_recovery_bound_J']),'original CN mixing PEwork identity')
            final={n:rk2(mixed[n],dt/2) for n in ('temp','salt')}
            for n in ('temp','salt'):
                oldtotal=np.sum(incoming[n].astype(L)*volume.reshape(-1,4));newtotal=np.sum(final[n].astype(L)*volume.reshape(-1,4));expected=L(dt)*np.sum(forcing[n].astype(L)*area.ravel());check(abs(newtotal-oldtotal-expected)<=L('1e-12')*max(1,abs(oldtotal)),'original forced inventory through symmetric tracer map '+n)
            return final,work,nmid
        initial={n:a[n][r][...,tau].reshape(-1,4) for n in ('temp','salt')};coarse,cwork,cnmid=step(initial,s['dt_mom']);first,fwork0,fnmid0=step(initial,s['dt_mom']/2);second,fwork1,fnmid1=step(first,s['dt_mom']/2);difference=fwork0+fwork1-cwork;time_differences.append(difference);p=OUT/('control-'+str(case['control'])+'.npz');np.savez_compressed(p,coarse_temp=coarse['temp'],coarse_salt=coarse['salt'],coarse_nmid=cnmid,first_temp=first['temp'],first_salt=first['salt'],first_nmid=fnmid0,second_temp=second['temp'],second_salt=second['salt'],second_nmid=fnmid1);report['cases'].append(dict(control=case['control'],frozen_coarse_work_J=float(cwork),frozen_fine_work_J=float(fwork0+fwork1),time_difference_J=float(difference),fields=ref(p)));save()
    shift=time_differences[1]-time_differences[0];report.update(status='verified',stage='complete',symmetric_frozen_time_effect_shift_J=float(shift),original_frozen_ordering_shift_J=calibration['frozen_tracer_prediction_J'],original_effect_allowance_J=SPEC['effect_shift_limit_J'],symmetric_frozen_component_screen_passed=bool(abs(shift)<=L(SPEC['effect_shift_limit_J'])),scope='Component diagnostic only: same frozen initial velocity and coarse coefficient per control, with RK2 half advection / full CN / RK2 half advection. Original initial tracers, forcing, fixed geometry and numerical allowance retained. Conservative inventory and CN PEwork checked. No evolving energy/source/root/pressure model, full coupled time gate, derivative, production fix or continuum claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','symmetric_frozen_time_effect_shift_J','original_frozen_ordering_shift_J','symmetric_frozen_component_screen_passed','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
