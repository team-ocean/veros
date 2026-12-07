"""Interpret stored friction against the independent preceding CN shear."""
from pathlib import Path
import json,hashlib,time,traceback,sys
import numpy as np
sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
import mpmath as mp
from eos5_column_reference_v2 import exact
mp.mp.dps=80
B=Path(__file__).resolve().parent;SP=B/'eos5-historical-shear-interpretation-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-historical-shear-interpretation-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],nodes=[],new_roots=0,new_native_calls=0,new_trajectories=0,new_AD=0,new_pressure_integrals=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {k:z[k] for k in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def snapshot(name,values):p=OUT/(name+'.npz');np.savez_compressed(p,**values);return ref(p)
try:
 checked(SPEC['producer'])
 for v in SPEC['sources']:checked(v)
 root=load(SPEC['candidate_root']);check(root['active_candidate_native_physical_root_verified'],'verifiedcandidatephysicalroot');host=arrays(root['inputs']);current=arrays(root['accepted']);temporal=load(SPEC['temporal']);past=arrays(temporal['halves'][0]['accepted_fields']);before=arrays(temporal['halves'][0]['initial']);carry=arrays(temporal['halves'][0]['endpoint']);check(np.array_equal(host['previous'],carry['previous_source']) and np.array_equal(host['energy'],carry['energy'].astype(float)),'exactstoredsourceandenergylineage');check(all(np.array_equal(host['high'][i].astype(L)+host['low'][i].astype(L),carry[k]) for i,k in enumerate(('T','S','U','V'))),'exactincomingphysicalfieldlineage');n=len(host['h']);check(n==14,'onearchived14nodecase');eps=exact(np.finfo(float).eps);M=[]
 for j in range(n-1):
  du=exact(before['U'][j+1])-exact(before['U'][j])+(exact(past['deltaU'][j+1])-exact(past['deltaU'][j]))/2;dv=exact(before['V'][j+1])-exact(before['V'][j])+(exact(past['deltaV'][j+1])-exact(past['deltaV'][j]))/2;M.append((du*du+dv*dv)/exact(host['d'][j])**2)
 M.append(mp.mpf(0));oldU=before['U'].astype(L)+past['deltaU'].astype(L)/2;oldV=before['V'].astype(L)+past['deltaV'].astype(L)/2;Mld=np.r_[(np.diff(oldU)**2+np.diff(oldV)**2)/host['d'][:-1].astype(L)**2,L(0)];max_source_error=mp.mpf(0);changed=[];inferred_diff=[]
 for j in range(n):
  source=exact(host['previous'][j]);mean_mu=exact(past['mean_mu'][j]);applied_mu=exact(past['input_mu'][j]);reference_power=M[j]*mean_mu;applied_power=M[j]*applied_mu;scale=max(abs(source),abs(reference_power),abs(applied_power));check(abs(exact(Mld[j])-M[j])<=mp.mpf('1e-16')+mp.mpf('1e-11')*abs(M[j]),'independentprecedingmidpointshear '+str(j));check(abs(exact(past['M'][j])-M[j])<=500*eps*max(abs(M[j]),abs(exact(past['M'][j]))) if M[j] else exact(past['M'][j])==0,'storedprecedingshearlineage '+str(j));check(max(abs(source-reference_power),abs(source-applied_power))<=500*eps*scale if scale else source==0,'original500epsfrictionsourcelineage '+str(j));max_source_error=max(max_source_error,abs(source-reference_power)/scale if scale else mp.mpf(0));N=exact(current['N'][j]);E=exact(host['energy'][j]);floor=exact(host['mu_floor']);raw=exact(host['ck'])*mp.sqrt(2/N)*E;native_shear=source/max(exact(1e-12),raw);candidate_shear=source/max(floor,raw);historical_shear=M[j];native_Pr=max(1,min(10,exact(6.6)*N/max(native_shear,exact(1e-12))));candidate_Pr=max(1,min(10,exact(6.6)*N/max(candidate_shear,exact(1e-12))));historical_Pr=max(1,min(10,exact(6.6)*N/max(historical_shear,exact(1e-12))));bg=exact(host['bg'][j]);fraction=exact(current['fraction']);thermal=[]
  for Pr in (native_Pr,candidate_Pr,historical_Pr):
   value=raw/Pr;thermal.append(fraction*bg+(1-fraction)*value if value<bg else value)
  if j==n-1:thermal=[mp.mpf(0)]*3
  changed_here=abs(thermal[1]-thermal[2])>mp.mpf('1e-13')*max(abs(thermal[1]),abs(thermal[2]),mp.mpf('1e-30'));entry=dict(node=j,historical_shear_squared=float(M[j]),native_inferred_shear_squared=float(native_shear),candidate_inferred_shear_squared=float(candidate_shear),preceding_mean_viscosity=float(mean_mu),current_raw_viscosity=float(raw),current_physical_viscosity=float(max(floor,raw)),native_Pr=float(native_Pr),candidate_Pr=float(candidate_Pr),historical_Pr=float(historical_Pr),native_thermal_diffusivity=float(thermal[0]),candidate_thermal_diffusivity=float(thermal[1]),historical_thermal_diffusivity=float(thermal[2]),mixing_law_changes=bool(changed_here))
  if M[j]:entry['candidate_relative_shear_error']=float(candidate_shear/M[j]-1);inferred_diff.append(abs(candidate_shear/M[j]-1))
  if thermal[1]:entry['relative_thermal_change_from_candidate']=float(thermal[2]/thermal[1]-1)
  report['nodes'].append(entry)
  if changed_here:changed.append(j)
  save()
 report.update(status='verified',stage='complete',historical_shear_interpretation_verified=True,candidate_recovers_historical_shear=bool(max(inferred_diff,default=mp.mpf(0))<=500*eps),historical_shear_changes_candidate_mixing=bool(changed),changed_mixing_nodes=changed,maximum_candidate_relative_shear_error=float(max(inferred_diff,default=mp.mpf(0))),maximum_relative_source_lineage_error=float(max_source_error),historical_shear=snapshot('80digit-historical-shear',dict(shear=np.array(list(map(str,M))))),source_inputs=dict(before=temporal['halves'][0]['initial'],preceding=temporal['halves'][0]['accepted_fields'],carry=temporal['halves'][0]['endpoint'],current=root['accepted']),decision='Thecurrent-viscositycandidateis alaggedsurrogate here;historical-shearinterpretationchangesmixingatthesavedstate.Afixed-stateconditionalcomparisonisrequiredbeforebroaderphysicalrecommendations.' if changed else 'Recordedhistoryandclampsproduceidenticalmixingatthesavedstate;intervalproofremainsscoperequiredbeforebroaderinterpretation.',scope='Oneactualactive-columnhistory/initialstate,independentlyreconstructedprecedingCNmidpointshear. Nochangedpowers/initialstates,physicalroot,trajectoryorAD. Existingcandidatephysical/numericalevidenceandnativeformula/failuresretained.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','historical_shear_interpretation_verified','candidate_recovers_historical_shear','historical_shear_changes_candidate_mixing','changed_mixing_nodes','maximum_candidate_relative_shear_error','maximum_relative_source_lineage_error','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
