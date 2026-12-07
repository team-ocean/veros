"""Independent full-law diagnosis of a frozen rejected physical-root trial."""
from pathlib import Path
import json,hashlib,time,traceback
import numpy as np
from scipy.integrate import solve_ivp
B=Path(__file__).resolve().parent;SP=B/'eos5-unclamped-upward-diagnosis-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-unclamped-upward-diagnosis-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();r=dict(status='running',checks=[],new_roots=0,new_AD=0,new_native_calls=0,full_law_ODEs=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return dict(z)
def save():r['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(r,indent=2)+'\n')
def check(value,name):r['checks'].append(dict(name=name,passed=bool(value)));save();assert value,name
try:
 checked(SPEC['producer']);parent=json.loads(checked(SPEC['parent']).read_text());check(parent['status']=='failed' and parent['current_model']=='preceding_shear','retainedfailureisprecedingshearbranchadmission');host=arrays(parent['inputs']);out=arrays(parent['root_trials'][-1]['point']);event=arrays(parent['root_trials'][-1]['event']);shear=arrays(parent['lagged_shear'])['lagged_shear'];check(int(event['status'])==2,'frozenintervalcertificatefailure');n=len(host['h']);N=out['N'];M=out['M'];Q=out['Q'];fraction=out['fraction'];duration=float(host['dt_mom']);ratio=float(host['dt_tracer'])/duration;Pr=np.clip(6.6*N/np.maximum(shear,1e-12),1,10);a=float(host['ck'])*np.sqrt(2/N);threshold=Pr*host['bg']/a;node=2;check(host['energy'][node]<threshold[node]<event['energy_path'][1,node],'frozenaffinepathcrossesbackgroundthresholdupward');r.update(node=node,Pr=Pr.tolist(),initial_energy=host['energy'].tolist(),background_threshold=threshold.tolist(),uncertified_affine_endpoint=event['energy_path'][1].tolist(),trajectories=[])
 scales=np.stack((np.maximum(host['energy'],1e-20),np.maximum(host['energy'],1e-20),np.maximum(out['input_mu'],1e-20),np.maximum(out['input_kh'],1e-20),np.maximum(float(host['ce'])*np.sqrt(N/2)*host['energy'],1e-20)));initial=np.zeros((5,n));initial[0]=host['energy']/scales[0]
 for method in ('DOP853','RK45'):
  calls=0;minimum=np.inf
  def rhs(t,y):
   global calls,minimum
   calls+=1;assert calls<=6000;E=y.reshape(5,n)[0]*scales[0];minimum=min(minimum,float(E.min()));assert np.all(E>=0);ell=np.maximum(float(host['mxl_min']),np.sqrt(2*E/N));assert np.max(ell)<np.min(host['h']);raw=float(host['ck'])*ell*np.sqrt(E);assert np.all(raw<float(host['mu_max']));mu=np.clip(raw,float(host['mu_floor']),float(host['mu_max']));thermal=raw/Pr;kh=np.where(thermal<host['bg'],fraction*host['bg']+(1-fraction)*thermal,thermal);kh[-1]=0;heat=float(host['ce'])*E**1.5/ell;return (np.stack((duration*(Q@E+M*mu+host['eke_rate']-ratio*N*kh-heat),E,mu,kh,heat))/scales).ravel()
  def upward(t,y):return y.reshape(5,n)[0,node]*scales[0,node]-threshold[node]
  upward.direction=1
  solution=solve_ivp(rhs,(0.,1.),initial.ravel(),method=method,rtol=2.3e-14,atol=2e-15,events=upward);r['full_law_ODEs']+=1;check(solution.success and len(solution.t_events[0])==1,'independentactualupwardcrossing '+method);last=solution.y[:,-1].reshape(5,n)*scales;p=OUT/(method+'.npz');np.savez_compressed(p,**dict(zip(('end','mean','mean_mu','mean_kh','heat'),last)));r['trajectories'].append(dict(method=method,nfev=solution.nfev,crossing_seconds=float(solution.t_events[0][0]*duration),minimum_stage_energy=minimum,fields=ref(p),mixing_work_J=float(out['work']),actual_mean_kh=last[3].tolist(),uncertified_mean_kh=out['mean_kh'].tolist()));save()
 times=[x['crossing_seconds'] for x in r['trajectories']];check(abs(times[0]-times[1])<1e-6,'independentcrossingtimeagreement');r.update(status='verified',actual_upward_background_crossing_verified=True,decision='Theprecedingsheartrialneedsanupwardthermal-branchcrossing;donotrelaxexistingcertificate. Addbidirectionaleventhandlingwithindependentreferencesbeforeattemptingtheunfinishedphysicalcomparison.',scope='Diagnosisofonefrozenrejectedmean-roottrial.Nophysicalrootacceptedforprecedingshear,noenergybalancedcomparisonclaim,noeventintegratorprecisionpromotion.')
except Exception:r.update(status='failed',error=traceback.format_exc())
finally:r.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:r.get(k) for k in ('status','actual_upward_background_crossing_verified','trajectories','seconds','error')}))
if r['status']!='verified':raise SystemExit(1)
