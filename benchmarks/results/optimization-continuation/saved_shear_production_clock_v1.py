"""Isolate the saved shear-production clock in capped energy moments."""
from pathlib import Path
import json,hashlib,time,traceback
import numpy as np
from scipy.integrate import solve_ivp
B=Path(__file__).resolve().parent;SP=B/'saved-shear-production-clock-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'saved-shear-production-clock-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],cases=[],native_evaluations=0,AD_calls=0,reference_ODE_integrations=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def array(label,**values):p=OUT/(label+'.npz');np.savez_compressed(p,**values);return ref(p)
try:
 checked(SPEC['producer']);batch=load(SPEC['time_batch']);saved=load(SPEC['time_saved']);check(saved['complete_paired_time_physical_reconstruction_verified'] and not saved['paired_time_screen_passed'],'original verified whole-window time failure');r=(slice(2,-2),slice(2,-2));count=512;results={}
 for case in batch['cases']:
  coarse=load(case['coarse'][0]['native']);a,b=read(coarse['initial']),read(coarse['endpoint']);s=coarse['settings'];dt=s['dt_mom'];shape=(128,4);energy=a['tke'][r][...,int(a['tau'])].reshape(shape);production=b['K_diss_v'][r].reshape(shape);nmid=b['research_capped_nmid'][r].reshape(shape);workn=nmid.copy();workn[:,-1]=0;full=b['research_capped_transport'];adv=read(coarse['transport_generator'])['generator'];vertical=full-adv;width=a['dzw'].astype(L).copy();width[-1]/=2;volume=a['area_t'][r][...,None].astype(L)*width;volume=volume.reshape(shape);fine=[load(row['native']) for row in case['fine'][:2]];generators=[read(row['transport_generator'])['generator'] for row in fine];check(all(np.array_equal(a[n],read(fine[0]['initial'])[n]) for n in a),'identical176field first coarse/fine input');check(np.array_equal(generators[0],adv),'first incoming advection generator identical');matrices=[full,full];productions=[read(row['endpoint'])['K_diss_v'][r].reshape(shape) for row in fine];limits=np.array([40.,100.,160.,80.]);check(np.all(nmid>0) and np.all(production>=0),'stable original capped diagnostic inputs');local={}
  for method in ('RK45','DOP853'):
   y=np.r_[energy.ravel(),np.zeros(3*count)];pieces=[]
   for index,q in enumerate(matrices):
    production=productions[index]
    def rhs(t,y):
     e=y[:count].reshape(shape)
     if np.any(e<0):raise ValueError('negative energy in isolated clock integration')
     root=np.sqrt(e);length=np.maximum(s['mxl_min'],np.minimum(np.sqrt(2*e/nmid),limits));viscosity=np.minimum(s['kappaM_max'],s['c_k']*length*root);damping=s['c_eps']*root/length
     if s['enable_tke_positive_diffusion']:damping=np.maximum(damping,s['c_eps']*np.sqrt(nmid/2))
     heat=damping*e;change=(q@e.ravel()).reshape(shape)+production-viscosity*workn-heat
     return np.r_[change.ravel(),e.ravel(),viscosity.ravel(),heat.ravel()]
    report['reference_ODE_integrations']+=1;save();check(report['reference_ODE_integrations']<=8,'eight piece integration cap');sol=solve_ivp(rhs,(0,dt/2),y,method=method,rtol=1e-13,atol=1e-17,max_step=dt/256);check(sol.success and np.min(sol.y[:count])>=0,'positive accurately integrated capped diagnostic');y=sol.y[:,-1];pieces.append(dict(samples=len(sol.t),minimum_energy=float(sol.y[:count].min())))
   end,mean,viscosity,heat=(y[i*count:(i+1)*count].reshape(shape)/(1 if i==0 else dt) for i in range(4));work=L(s['rho_0'])*L(dt)*np.sum(viscosity.astype(L)*workn.astype(L)*volume);local[method]=dict(end=end,mean=mean,viscosity=viscosity,heat=heat,work=work);report['cases'].append(dict(control=case['control'],method=method,physical_diagnostic_work_J=float(work),moments=array(str(case['control'])+'-'+method,end=end,mean=mean,mean_viscosity=viscosity,mean_heat=heat),pieces=pieces));save()
  first,second=local['RK45'],local['DOP853'];check(all(np.allclose(first[n],second[n],rtol=1e-11,atol=1e-16) for n in ('end','mean','viscosity','heat')) and abs(first['work']-second['work'])<=L('.01'),'original independent method moment and point-work precision');results[case['control']]=second['work']
 coarse_rows={c['control']:c['intervals'][0]['physical_work_J'] for c in saved['cases'] if c['resolution']=='coarse'};fine_rows={c['control']:sum(L(v['physical_work_J']) for v in c['intervals'][:2]) for c in saved['cases'] if c['resolution']=='fine'};coarse_effect=L(coarse_rows[1.001])-L(coarse_rows[1.]);fine_effect=fine_rows[1.001]-fine_rows[1.];hybrid_effect=results[1.001]-results[1.];correction=hybrid_effect-coarse_effect;defect=fine_effect-coarse_effect;report.update(status='verified',saved_shear_production_clock_isolation_verified=True,first_coarse_effect_J=float(coarse_effect),first_fine_effect_J=float(fine_effect),first_time_defect_J=float(defect),hybrid_effect_J=float(hybrid_effect),isolated_production_correction_J=float(correction),fraction_first_defect_accounted=float(correction/defect),remaining_first_defect_J=float(fine_effect-hybrid_effect),scope='First original coarse interval only at both original circulation controls. Two saved fine shear-production rates replace only the coarse production clock, holding coarse full transport,Nmid and all constitutive inputs fixed. Independent capped RK45/DOP853 moments agree at original bounds. This hybrid is a numerical diagnostic, not a coupled physical state, a repaired native map or a complete causal decomposition. Coupled coefficient feedback and all other clocks remain separate; original time failure and discrete sensitivities retained.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','isolated_production_correction_J','fraction_first_defect_accounted','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
