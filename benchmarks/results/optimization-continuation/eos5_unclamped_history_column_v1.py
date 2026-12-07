"""Admit one unchanged archived column with unclamped active-viscosity history."""
from pathlib import Path
import json,hashlib,time,traceback
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'eos5-unclamped-history-column-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-unclamped-history-column-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],new_native_calls=0,new_roots=0,new_trajectories=0,new_AD=0,counts={})
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
try:
 checked(SPEC['producer'])
 for v in SPEC['sources']:checked(v)
 historical=load(SPEC['historical_parent']);s=historical['response_settings'];feedback=load(SPEC['original_selection']);check(feedback['saved_feedback_coverage_and_candidate_verified'] and feedback['source_state']==SPEC['source_state'],'sameoriginalglobalarchive');fields=['tau','taum1','taup1','time','itt','kbot','maskW','area_t','dzt','dzw','zt','zw','xt','yt','temp','salt','u','v','w','tke','eke','Nsqr','kappaM','kappaH','sqrttke','mxl','Prandtlnumber','K_diss_v','eke_diss_iw','eke_diss_tke','forc_tke_surface','tke_surf_corr']
 with np.load(checked(SPEC['source_state']),allow_pickle=False) as z:a={k:z[k] for k in fields}
 old=int(a['taum1']);width=a['dzw'].astype(L).copy();width[-1]/=2;eligible=[];same=[];counts=dict(interior_columns=0,geometry=0,positive_energy_stable_sources=0,free_uncapped=0,unclamped_any=0,unclamped_active=0)
 for i in range(2,a['area_t'].shape[0]-2):
  for j in range(2,a['area_t'].shape[1]-2):
   counts['interior_columns']+=1;kb=int(a['kbot'][i,j])-1
   if kb<1 or len(width)-kb<4:continue
   counts['geometry']+=1;E=a['tke'][i,j,kb:,old];N=a['Nsqr'][i,j,kb:,old];source=a['K_diss_v'][i,j,kb:]
   if not (np.all(E>0) and np.all(N>10e-12/6.6) and np.all(a['eke'][i,j,kb:,old]>=0) and np.all(a['eke_diss_iw'][i,j,kb:]>=0) and np.all(source>=0)):continue
   counts['positive_energy_stable_sources']+=1;length=np.sqrt(2*E/N);raw=s['c_k']*length*np.sqrt(E);h=a['dzt'][kb:]
   if not (np.all(length>s['mxl_min']) and np.max(length)<np.min(h) and np.all(raw<s['kappaM_max'])):continue
   counts['free_uncapped']+=1;physical=np.maximum(s['kappaM_min'],raw);Pr=np.clip(6.6*N/np.maximum(source/physical,1e-12),1,10);unclamped=(Pr[:-1]>1+1e-8)&(Pr[:-1]<10-1e-8)
   if not np.any(unclamped):continue
   counts['unclamped_any']+=1;active=raw[:-1]>s['kappaM_min']*(1+1e-12)+1e-11;target=unclamped&active
   if not np.any(target):continue
   counts['unclamped_active']+=1;weight=L(s['rho_0'])*L(a['area_t'][i,j])*width[kb:];score=np.sum(source[:-1].astype(L)*np.maximum(1-L(s['kappaM_min'])/physical[:-1].astype(L),0)*weight[:-1]*target);item=(float(score),i,j,kb)
   if score<=0:continue
   eligible.append(item)
   if kb==1:same.append(item)
 report.update(counts=counts,eligible_same14level_columns=len(same),eligible_other_columns=len(eligible)-len(same),source_state=SPEC['source_state']);save();selection=same if same else eligible
 if selection:
  score,i,j,kb=max(selection);E=a['tke'][i,j,kb:,old];N=a['Nsqr'][i,j,kb:,old];raw=s['c_k']*np.sqrt(2*E/N)*np.sqrt(E);physical=np.maximum(s['kappaM_min'],raw);source=a['K_diss_v'][i,j,kb:];Pr=np.clip(6.6*N/np.maximum(source/physical,1e-12),1,10);check(np.allclose(physical,a['kappaM'][i,j,kb:],rtol=1e-12,atol=1e-11),'selectedcolumnnativeviscosityreconstructed');Prld=np.clip(L(6.6)*N.astype(L)/np.maximum(source.astype(L)/np.maximum(L(s['kappaM_min']),L(s['c_k'])*np.sqrt(2*E.astype(L)/N.astype(L))*np.sqrt(E.astype(L))),L(1e-12)),1,10);check(np.allclose(Pr,Prld,rtol=1e-11,atol=1e-16),'independentselectedPrandtlformula');profiles={k:a[k][i,j].copy() for k in fields if a[k].ndim>=2 and a[k].shape[:2]==a['area_t'].shape};profiles.update({k:a[k].copy() for k in ('dzt','dzw','zt','zw','tau','taum1','taup1','time','itt')});path=OUT/'selected-column.npz';np.savez_compressed(path,**profiles);mask=(Pr[:-1]>1+1e-8)&(Pr[:-1]<10-1e-8)&(raw[:-1]>s['kappaM_min']*(1+1e-12)+1e-11);report['selected']=dict(native_index=[i,j],longitude=float(a['xt'][i]),latitude=float(a['yt'][j]),kbot=kb+1,wet_levels=len(E),minimum_incoming_TKE=float(np.min(E)),minimum_active_interior_Pr=float(np.min(Pr[:-1][mask])),maximum_active_interior_Pr=float(np.max(Pr[:-1][mask])),active_interior_nodes=np.flatnonzero(mask).tolist(),viscosity_to_floor_max=float(np.max(physical/s['kappaM_min'])),friction_proxy_W=score,profiles=ref(path),captured_Pr=Pr.tolist(),selection='Maximumcapturedpositivefrictionweightedbyviscosityexcessattheactiveunclippednodes;preferoriginal14-levelgeometry.All archivedphysicalfieldsunchanged.Nosourcehistoryornewphysicalrootclaim.')
 report.update(status='verified',stage='complete',unclamped_history_column_admission_verified=True,unclamped_active_column_found=bool(selection),scope='Onefrozenglobaldefault3600sarchive,unchangedphysicalprofileeligibilityandpositivefree/uncappedeventdomain. Capturedfrictionandviscosityprovideanunclipped-diagnosticadmissionproxy,notyetatime-alignedcausalcolumnhistoryorpassingphysicalresponse. Ifnonefound,themethodadmissionbarrierisretained;noPr10fallback/seed/clipping.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','unclamped_history_column_admission_verified','unclamped_active_column_found','counts','selected','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
