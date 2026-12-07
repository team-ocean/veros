"""Saved-state feedback coverage and an actual nonnegative-energy profile selector."""
from pathlib import Path
import hashlib,json,time,traceback,sys
import numpy as np
sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
import mpmath as mp
from eos5_prognostic_column_v1 import length
B=Path(__file__).resolve().parent;SP=B/'eos5-feedback-screen-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-feedback-screen-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],native_evaluations=0,AD_calls=0,new_ODE_integrations=0,new_roots=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
try:
 checked(SPEC['producer']);checked(SPEC['constitutive_helper']);parent=load(SPEC['prognostic_result']);check(parent['actual_EOS5_multirate_prognostic_column_verified'],'accepted coupledphysicalroot');ps=load(parent['specification']);funding=load(ps['funding_result']);fs=load(funding['specification']);inc=load(fs['increment_result']);es=load(load(load(inc['specification'])['energy_result'])['specification']);floor=load(es['floor_result']);hist=load(es['historical_parent']);s=hist['response_settings']
 with np.load(checked(parent['accepted_root']),allow_pickle=False) as z:v={n:z[n] for n in z.files}
 N=v['N'];E=v['energy_path'];ratio=s['dt_tracer']/s['dt_mom'];fraction=float(v['fraction']);raw=np.array([np.minimum(s['kappaM_max'],s['c_k']*length(e,N,v['h'],s)*np.sqrt(e)) for e in E]);maximum_raw_ratio=float(np.max(raw/s['kappaM_min']));check(maximum_raw_ratio<1,'actual savedtrajectory never crosses viscosityfloor');gamma_mix=ratio*(1-fraction)*s['c_k']*np.sqrt(2*N)/10;gamma_heat=s['c_eps']*np.sqrt(N/2);A=np.diag(gamma_mix+gamma_heat)-v['Q'];b=v['source0']-ratio*fraction*v['bg']*N;eq=np.linalg.solve(A,b);critical=s['kappaM_min']*np.sqrt(N/2)/s['c_k'];free_at_critical=np.sqrt(2*critical/N);cap_free=bool(np.max(free_at_critical)<np.min(v['h']));mix_floor_bound=bool(np.all(gamma_mix>=gamma_heat));pr10=bool(np.all(6.6*N/1e-12>=10));mp.mp.dps=80;Am=mp.matrix([[mp.mpf(float(x)) for x in row] for row in A]);bm=mp.matrix([mp.mpf(float(x)) for x in b]);em=mp.lu_solve(Am,bm);mp_ratio=max(em[j]/mp.mpf(float(critical[j])) for j in range(len(N)));check(np.all(b>=0) and np.all(eq>=0) and np.allclose(eq,[float(x) for x in em],rtol=1e-12,atol=1e-16),'independent positive linearcomparison equilibrium');subcritical=cap_free and mix_floor_bound and pr10 and bool(mp_ratio<1);report['feedback_coverage']=dict(maximum_sampled_raw_viscosity_to_floor_ratio=maximum_raw_ratio,maximum_linear_equilibrium_to_floor_threshold=float(mp_ratio),geometric_length_limits_inactive_through_threshold=cap_free,mixing_sink_dominates_heat_floor_difference=mix_floor_bound,native_fresh_Prandtl_is10=pr10,nonnegative_comparison_forcing=bool(np.all(b>=0)),frozen_system_viscosity_activation_excluded=subcritical,argument='Below the viscositythreshold,uncappedbuoyancylength makes rawnu linearinE. For the minimumlength segment,combined mixing/heat loss is at least the linearcomparison loss when gamma_mix>=gamma_heat. Native geometriccaps are inactive belowthreshold. Cooperative conservativeQand nonnegativeforcing imply the positive equilibrium bounds trajectories fromzero. The bound applies only to the accepted frozenN/M/Q/EKErate,not futurechangingthermodynamics.');save()
 state=next(x for x in hist['comparisons'] if x['step']==3600)['production_state'];fields=['tau','taum1','taup1','time','itt','kbot','maskW','area_t','dzt','dzw','zt','zw','xt','yt','temp','salt','u','v','w','tke','eke','Nsqr','kappaM','kappaH','sqrttke','mxl','Prandtlnumber','K_diss_v','eke_diss_iw','eke_diss_tke','forc_tke_surface','tke_surf_corr']
 with np.load(checked(state),allow_pickle=False) as z:a={n:z[n] for n in fields}
 old=int(a['taum1']);width=a['dzw'].astype(L).copy();width[-1]/=2;eligible=[];same_geometry=[]
 for i in range(2,a['area_t'].shape[0]-2):
  for j in range(2,a['area_t'].shape[1]-2):
   kb=int(a['kbot'][i,j])-1
   if kb<1 or len(width)-kb<4:continue
   energy=a['tke'][i,j,kb:,old];nn=a['Nsqr'][i,j,kb:,old]
   if not (np.all(energy>=0) and np.all(nn>0) and np.all(a['eke'][i,j,kb:,old]>=0) and np.all(a['eke_diss_iw'][i,j,kb:]>=0) and np.allclose(a['Prandtlnumber'][i,j,kb:],10,rtol=1e-12,atol=1e-11)):continue
   mu=a['kappaM'][i,j,kb:];active=mu>s['kappaM_min']*(1+1e-12)+1e-11
   if not np.any(active):continue
   weight=L(s['rho_0'])*L(a['area_t'][i,j])*width[kb:];score=np.sum(np.maximum(a['K_diss_v'][i,j,kb:].astype(L),0)*np.maximum(1-L(s['kappaM_min'])/mu.astype(L),0)*weight);item=(float(score),i,j,kb,int(np.sum(active)),float(np.max(mu/s['kappaM_min'])))
   if score<=0:continue
   eligible.append(item)
   if kb==1:same_geometry.append(item)
 report.update(eligible_same14level_columns=len(same_geometry),eligible_other_resolved_columns=len(eligible)-len(same_geometry));selection=same_geometry if same_geometry else eligible
 if selection:
  score,i,j,kb,active,max_mu_ratio=max(selection);profiles={n:a[n][i,j].copy() for n in fields if a[n].ndim>=2 and a[n].shape[:2]==a['area_t'].shape};profiles.update({n:a[n].copy() for n in ('dzt','dzw','zt','zw','tau','taum1','taup1','time','itt')});cp=OUT/'active-column.npz';np.savez_compressed(cp,**profiles);energy=a['tke'][i,j,kb:,old];nn=a['Nsqr'][i,j,kb:,old];native_length=length(energy,nn,a['dzt'][kb:],s);mu=np.maximum(s['kappaM_min'],np.minimum(s['kappaM_max'],s['c_k']*native_length*np.sqrt(energy)));check(np.allclose(mu,a['kappaM'][i,j,kb:],rtol=1e-12,atol=1e-11),'selected incomingprofile independentlyreproduces nativeviscosity');report['selected_active_column']=dict(native_index=[i,j],longitude=float(a['xt'][i]),latitude=float(a['yt'][j]),kbot=kb+1,wet_levels=len(width)-kb,active_viscosity_nodes=active,maximum_viscosity_to_floor_ratio=max_mu_ratio,positive_source_excess_proxy_W=score,minimum_incoming_TKE=float(np.min(energy)),physical_incoming_TKE_J=float(np.sum(energy.astype(L)*L(s['rho_0'])*L(a['area_t'][i,j])*width[kb:])),profiles=ref(cp),selection='Maximum captured positive-friction source weighted by viscosityexcess among whole-column nonnegativeTKE/EKE,stableN,nonnegativeEKErate andPr10profiles. Prefer identical14wetlevel/kbot2geometry. All inputs unchanged;sourceproxyis not a forward prediction.')
 report.update(status='verified',saved_feedback_coverage_and_candidate_verified=True,source_state=state,scope='Saved acceptedroot coverage and a rigorous frozen-linearcomparison bound where its sufficientconditions hold. One archivedglobalprofile selection with unchangednonnegativeenergy/forcing/metrics,not a newphysicalrun or proofsourcefeedbackpasses. No changedforcing,radius,clipping,longerhorizon or native/globaladoption.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','saved_feedback_coverage_and_candidate_verified','feedback_coverage','eligible_same14level_columns','selected_active_column','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
