"""Reconstruct the paired decision from retained physical arrays without an ODE."""
import os
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
from pathlib import Path
import hashlib,json,time,traceback
import numpy as np
B=Path(__file__).resolve().parent
SP=B/'meridional-row-reference-saved-v2-specification.json'
SPEC=json.loads(SP.read_text());OUT=B/'meridional-row-reference-saved-v2-cpu';OUT.mkdir(exist_ok=False)
START=time.perf_counter();L=np.longdouble
report=dict(status='running',checks=[],native_evaluations=0,AD_calls=0,ODE_integrations=0,points=[])
def ref(p):
 p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):
 assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():
 report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):
 report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
try:
 checked(SPEC['producer']);raw=load(SPEC['reference']);spec=load(raw['specification'])
 check(raw['status']=='verified' and all(c['passed'] for c in raw['checks']),'reference physical and independent-integrator checks passed')
 check(raw['native_evaluations']==raw['AD_calls']==0 and raw['local_roots']==2 and raw['conditional_integrations']==10,'two finer roots without new native or derivative work')
 coarse=[];fine=[];r=(slice(2,-2),slice(2,-2));eps=L(np.finfo(float).eps)
 for calibration,solution in zip(raw['calibration'],raw['solutions'],strict=True):
  native=load(calibration['native']);a=arrays(native['initial']);b=arrays(native['endpoint']);s=native['settings'];audit=load(calibration['audit']);f=arrays(solution['input']);v=arrays(solution['fields']);t=int(f['tau'])
  check(audit['complete_native_capped_primal_verified'],'accepted independent coarse physical audit')
  h=f['dzt'].astype(L);width=f['dzw'].astype(L).copy();width[-1]/=2
  dy=L(200000)/4;dx=L(200000)/64;area=dx*dy;volume=area*width;rho=L(s['rho_0']);dt=L(s['dt_mom'])
  original=rho*dt*np.sum(b['kappaM'][r][...,:3].astype(L)*b['research_capped_nmid'][r][...,:3].astype(L)*a['area_t'][r][...,None].astype(L)*width[:3]);coarse.append(original)
  k=v['k'].reshape(64,4,4).astype(L);n=v['nmid'].reshape(64,4,4).astype(L)
  work=rho*dt*np.sum(k[...,:3]*n[...,:3]*volume[:3]);fine.append(work)
  check(abs(work-L(solution['work_J']))<=L('.01') and abs(original-L(audit['mixing_work_J']))<=L('.01'),'saved scalar work reconstructed independently')
  check(np.max(abs(k-v['target'].reshape(64,4,4))/np.maximum(k,v['target'].reshape(64,4,4)))<=L('1e-13'),'saved constitutive root retains original tolerance')
  initial=f['tke'][r][...,t].astype(L);end=v['end'].reshape(64,4,4).astype(L);mean=v['mean'].astype(L);production=v['production'].reshape(64,4,4).astype(L);flow=dt*(v['transport'].astype(L)@mean.ravel()).reshape(64,4,4);heat=dt*v['heat'].reshape(64,4,4).astype(L);debit=dt*k*n;debit[...,-1]=0
  balance=initial+dt*production+flow-end-debit-heat;scale=np.max(initial+dt*production+np.maximum(flow,0));ratio=np.max(abs(balance))/scale
  check(ratio<=500*eps and np.all(end>=0),'saved physical turbulence energy identity and positivity')
  bank=f['research_background_energy'][r].astype(L);bg=dt*v['background'].reshape(64,4,4).astype(L)*n;bg[...,-1]=0
  check(np.all(bank-bg>=0),'saved mixing uses only available background energy')
  u=f['u'][r][...,t].astype(L);vv=f['v'][r][...,t].astype(L);w=f['w'][r][...,t].astype(L);div=(u-f['u'][1:-3,2:-2,:,t].astype(L))/dx+(vv-f['v'][2:-2,1:-3,:,t].astype(L))/dy;dw=np.concatenate((w[...,:1],np.diff(w,axis=-1)),axis=-1)/h
  check(np.max(abs(div+dw))<=500*eps*np.max(abs(div)+abs(dw)),'saved finer input satisfies independent finite-volume continuity')
  midpoint_v=(vv+v['v'].reshape(64,4,4).astype(L))/2;kv=np.zeros_like(k);kv[:,:-1]=(k[:,:-1]+k[:,1:])/2;stress=np.zeros_like(k);stress[...,:-1]=kv[...,:-1]*(np.diff(midpoint_v,axis=-1)/f['dzw'][:-1].astype(L))**2*f['maskV'][r][...,:-1];source=(stress+np.concatenate((np.zeros_like(stress[:,:1]),stress[:,:-1]),axis=1))/2
  after=v['v'].reshape(64,4,4).astype(L);change=rho/2*np.sum((after-vv)*(after+vv)*area*h*f['maskV'][r]);credit=rho*dt*np.sum(source*volume);bound=500*eps*(rho/2*np.sum((after**2+vv**2)*area*h*f['maskV'][r])+abs(credit))
  check(credit>0 and abs(change+credit)<=bound,'saved finer meridional friction credits the available mechanical energy')
  report['points'].append(dict(control=solution['control'],coarse_work_J=float(original),fine_work_J=float(work),bank_relative_error=float(ratio),V_friction_credit_residual_J=float(change+credit),V_original_bound_J=float(bound)));save()
 c=coarse[1]-coarse[0];f=fine[1]-fine[0];shift=f-c;limit=L(float('35.8576027387391'));uncertainty=L('.04')
 check(abs(shift-L(raw['effect_shift_J']))<=L('1e-8'),'paired response independently reconstructed from saved arrays')
 check(L(spec['effect_budget_J'])==limit and abs(shift)+uncertainty<=limit,'unchanged numerical useful-effect budget passed with point uncertainty')
 report.update(status='verified',paired_meridional_saved_decision_verified=True,coarse_effect_J=float(c),fine_effect_J=float(f),effect_shift_J=float(shift),effect_budget_J=float(limit),point_allowance_J=float(uncertainty),scope='Independent saved-array work,energy,continuity and meridional credit reconstruction. No native Ny4 or derivative claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','paired_meridional_saved_decision_verified','effect_shift_J','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
