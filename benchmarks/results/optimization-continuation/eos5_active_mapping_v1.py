"""Actual-profile multirate coupled turbulence/source/mixing reference root."""
from pathlib import Path
import ast,hashlib,json,time,traceback,types,zipfile,sys
import numpy as np
sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
import mpmath as mp
from eos5_prognostic_column_v2 import conditional
from eos5_increment_column_v1 import conjugates
B=Path(__file__).resolve().parent;SP=B/'eos5-active-mapping-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-active-mapping-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],native_evaluations=0,AD_calls=0,root_trials=0,DOP853_integrations=0,RK45_integrations=0,high_precision_column_solves=0,pressure_integrals=0,trial_summaries=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def mp_solve(old,coef,dt):
 n=len(h);A=mp.eye(n)*0
 for j in range(n-1):
  q=mp.mpf(float(coef[j]))/mp.mpf(float(d[j]));A[j,j]-=q/mp.mpf(float(h[j]));A[j,j+1]+=q/mp.mpf(float(h[j]));A[j+1,j]+=q/mp.mpf(float(h[j+1]));A[j+1,j+1]-=q/mp.mpf(float(h[j+1]))
 I=mp.eye(n);x=mp.matrix([mp.mpf(float(v)) for v in old]);report['high_precision_column_solves']+=1;return mp.lu_solve(I-mp.mpf(dt)/2*A,(I+mp.mpf(dt)/2*A)*x)
def observer(item):
 p=OUT/'first-negative-stage.npz';assert not p.exists();np.savez_compressed(p,**item);report['negative_stage']=ref(p);save()
def snapshot(label,v):
 p=OUT/(label+'.npz');np.savez_compressed(p,**v);return ref(p)
try:
 checked(SPEC['producer']);checked(SPEC['helper']);checked(SPEC['increment_helper']);dependency=load(SPEC['reference_dependency']);check(mp.__version__==dependency['version'] and all(hashlib.sha256((Path(dependency['root'])/n).read_bytes()).hexdigest()==d for n,d in dependency['source_sha256'].items()),'pinned independent80digitreference');funding=load(SPEC['funding_result']);check(funding['actual_column_two_clock_funding_verified'],'accepted fixedcoefficient control');fs=load(funding['specification']);prior=load(fs['increment_result']);es=load(load(load(prior['specification'])['energy_result'])['specification']);floor=load(es['floor_result']);historical=load(es['historical_parent']);s=historical['response_settings'];check(s['tke_mxl_choice']==2 and s['enable_Prandtl_tke'] and not s['enable_tke_positive_diffusion'] and s['enable_eke'] and not s['enable_idemix'] and not s['enable_partial_cells'],'declared native constitutivebranches')
 with zipfile.ZipFile(checked(floor['archived_sources'])) as z:TEXT=z.read('veros/core/density/gsw.py').decode();archived_tke=z.read('veros/core/tke.py');check(hashlib.sha256(archived_tke).hexdigest()==historical['provenance']['source_sha256']['veros/core/tke.py'],'immutable constitutive source')
 p0=checked(SPEC['energy_producer']);nodes=[n for n in ast.parse(p0.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ('functions','reference_energy')];exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p0),'exec'),globals());mp.mp.dps=80;MP=types.SimpleNamespace(asarray=lambda x:x,sqrt=mp.sqrt,log=mp.log,maximum=max);G=functions(TEXT,MP);F=functions(TEXT,np);C=functions(checked(SPEC['stable_density_source']).read_text(),np)
 for D in (F,C):
  for name in list(D):
   if name=='rho0' or (name.startswith('v') and name[1:].isdigit()):D[name]=L(D[name])
 candidate=load(SPEC['candidate_result']);check(candidate['saved_feedback_coverage_and_candidate_verified'],'accepted unchangedactiveprofile');check(candidate['selected_active_column']['kbot']==2 and candidate['selected_active_column']['wet_levels']==14,'identical14wetlevelgeometry');
 with np.load(checked(candidate['selected_active_column']['profiles']),allow_pickle=False) as z:a={n:z[n] for n in z.files}
 kb=int(a['kbot'])-1;old=int(a['taum1']);T,S,U,V=(a[n][kb:,old] for n in ('temp','salt','u','v'));h,d,p=a['dzt'][kb:],a['dzw'][kb:],abs(a['zt'][kb:]);bg=np.maximum(s['kappaH_min'],(.8+1.05/s['pi']*np.arctan((-a['zw'][kb:]-2500.)/222.2))*1e-4);bg[-1]=0;rho=L(s['rho_0']);area=L(a['area_t']);dt=s['dt_mom'];tracer_dt=s['dt_tracer'];eps=L(np.finfo(float).eps);width=d.copy();width[-1]/=2;weights=rho*area*width.astype(L)
 energy0=a['tke'][kb:,old].astype(float);check(np.all(energy0>=0),'unchangednonnegative incomingphysicalTKE');eke0=a['eke'][kb:,old].astype(L);rate=a['eke_diss_iw'][kb:].astype(L);check(np.all(eke0>=0) and np.all(rate>=0),'nonnegativecapturedEKEdonor/rate');eke_debit=np.minimum(eke0,L(dt)*rate)*(1-8*eps);eke_end=eke0-eke_debit
 check(np.all(eke0>=0) and np.all(eke_debit>=0) and np.all(eke_end>=0) and np.all(eke_debit<=eke0),'same finite nonnegativeEKEdonor');stability=lambda temp,salt:-L(s['grav'])/rho*(C['gsw_rho'](salt[1:],temp[1:],p[:-1].astype(L))-C['gsw_rho'](salt[:-1],temp[:-1],p[:-1].astype(L)))/d[:-1].astype(L);Npre=stability(T.astype(L),S.astype(L));N0=np.r_[Npre,Npre[-1]].astype(float);data=dict(energy=energy0,T=T,S=S,U=U,V=V,h=h,d=d,bg=bg,width=width,N0=N0,eke_rate=np.asarray(eke_debit/L(dt),dtype=float),previous_source=np.zeros(len(h)),stability=lambda temp,salt:np.r_[stability(temp,salt),stability(temp,salt)[-1]].astype(float));n=len(h);report.update(stage='coupled-root',initialization='Unchanged captured nonnegativeTKE/T/S/U/V with finite EKE donor;freshzero prior-sourcehistory. CapturedPr10matches nativefreshzero-historyrule. No signedstate clipping.');save();initial=np.r_[np.log(a['kappaM'][kb:]/s['kappaM_min']),np.log(a['kappaH'][kb:-1]/bg[:-1])]
 def unpack(z):return s['kappaM_min']*np.exp(z[:n]),np.r_[bg[:-1]*np.exp(z[n:]),0.]
 with np.load(checked(SPEC['point']),allow_pickle=False) as z:point={n:z[n] for n in z.files}
 mu,kh=point['input_mu'],point['input_kh'];report.update(stage='one-independent-RK45');report['RK45_integrations']=1;save();ind=conditional(data,mu,kh,s,method='RK45',observer=observer);check(ind['stage_minimum']>=0 and np.all(ind['end']>=0),'strict independentall-stage energy');dop_res=np.r_[np.log(point['mean_mu']/mu),np.log(point['mean_kh'][:-1]/kh[:-1])];rk_res=np.r_[np.log(ind['mean_mu']/mu),np.log(ind['mean_kh'][:-1]/kh[:-1])];delta=rk_res-dop_res;dop_norm=float(np.max(abs(dop_res)));rk_norm=float(np.max(abs(rk_res)));mapping_norm=float(np.max(abs(delta)));checks=[]
 for key in ('end','mean','mean_mu','mean_kh','heat'):
  oldv=point[key];newv=ind[key];scale=1e-16+1e-11*abs(oldv);checks.append(dict(moment=key,passed=bool(np.allclose(newv,oldv,rtol=1e-11,atol=1e-16)),maximum_absolute_difference=float(np.max(abs(newv-oldv))),maximum_original_tolerance_fraction=float(np.max(abs(newv-oldv)/scale))))
 classification='mapping_accuracy_primary_at_point' if mapping_norm>=dop_norm else ('bounded_root_path_primary_at_point' if mapping_norm<=.1*dop_norm else 'not_separated_at_point');report['mapping_fields']=snapshot('independent-mapping',{**ind,'mu':mu,'kh':kh,'DOP853_root_residual':dop_res,'RK45_root_residual':rk_res,'mapping_difference':delta});check(abs(dop_norm-SPEC['original_DOP853_root_residual'])<=500*np.finfo(float).eps*max(1,dop_norm),'exact savedpoint/rootresidual lineage');report.update(status='verified',stage='complete',independent_active_mapping_comparison_verified=True,diagnostic_classification=classification,DOP853_root_residual=dop_norm,RK45_root_residual=rk_norm,mapping_disagreement=mapping_norm,disagreement_to_DOP853_root_residual_ratio=mapping_norm/dop_norm,original_moment_comparisons=checks,all_original_moment_comparisons_passed=all(c['passed'] for c in checks),original_root_iteration_threshold=1e-13,mapping_disagreement_to_root_iteration_threshold=mapping_norm/1e-13,scope='Exactlyone independentRK45conditional atbest savedactiveprofiletrial;no newDOP853/root/native/AD. Measuredmappingcomparison and its originalmomentchecks only. A verifiedcomparisonofafailedroot/momentgate doesnotadmitthephysicalroot or itsderivatives. Differentmethoddisagreement is not alone a certifiedabsoluteerrorbound.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','independent_active_mapping_comparison_verified','diagnostic_classification','DOP853_root_residual','RK45_root_residual','mapping_disagreement','all_original_moment_comparisons_passed','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
