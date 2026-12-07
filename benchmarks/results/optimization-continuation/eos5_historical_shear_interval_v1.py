"""Interpret stored friction against the independent preceding CN shear."""
from pathlib import Path
import json,hashlib,time,traceback,sys
import numpy as np
sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
import mpmath as mp
from eos5_column_reference_v2 import exact
mp.mp.dps=80
B=Path(__file__).resolve().parent;SP=B/'eos5-historical-shear-interval-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-historical-shear-interval-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],comparisons=[],new_roots=0,new_native_calls=0,new_trajectories=0,new_AD=0,new_pressure_integrals=0)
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
 prior=load(SPEC['initial_interpretation']);check(prior['historical_shear_interpretation_verified'] and not prior['candidate_recovers_historical_shear'] and not prior['historical_shear_changes_candidate_mixing'],'resolvedinitialshear/clampdecision');root=load(SPEC['candidate_root']);host=arrays(root['inputs']);out=arrays(root['accepted']);event=arrays(root['accepted_event']);count=int(event['segment_count']);n=len(host['h']);check(int(event['status'])==0 and bool(event['continuous_branch_certified']) and count==SPEC['budget']['accepted_segments'] and n==14,'certifiedsavedcandidateinterval');M=[mp.mpf(str(x)) for x in arrays(prior['historical_shear'])['shear']];changed=[];maxerr=mp.mpf(0)
 for i in range(count+1):
  for j in range(n):
   N=exact(out['N'][j]);E=exact(event['energy_path'][i,j]);raw=exact(host['ck'])*mp.sqrt(2/N)*E;previous=exact(host['previous'][j]);physical=max(exact(host['mu_floor']),raw);candidatePr=max(1,min(10,exact(6.6)*N/max(previous/physical,exact(1e-12))));historicalPr=max(1,min(10,exact(6.6)*N/max(M[j],exact(1e-12))));fraction=exact(out['fraction']);bg=exact(host['bg'][j]);rates=[]
   for Pr in (candidatePr,historicalPr):
    thermal=raw/Pr;rates.append(fraction*bg+(1-fraction)*thermal if thermal<bg else thermal)
   if j==n-1:rates=[mp.mpf(0)]*2
   rawld=L(host['ck'])*np.sqrt(L(2)/L(out['N'][j]))*L(event['energy_path'][i,j]);Prld=np.clip(L(6.6)*L(out['N'][j])/max(L(prior['nodes'][j]['historical_shear_squared']),L(1e-12)),1,10);rawthermal=rawld/Prld;historicalld=L(out['fraction'])*L(host['bg'][j])+(1-L(out['fraction']))*rawthermal if rawthermal<L(host['bg'][j]) else rawthermal
   if j==n-1:historicalld=L(0)
   error=abs(exact(historicalld)-rates[1]);maxerr=max(maxerr,error);check(error<=mp.mpf('1e-16')+mp.mpf('1e-11')*abs(rates[1]),'independenthistoricalrate '+str(i)+'/'+str(j));resolved=abs(rates[1]-rates[0])>mp.mpf('1e-13')*max(abs(rates[0]),abs(rates[1]),mp.mpf('1e-30'));entry=dict(endpoint=i,time_seconds=float(event['times'][i]),node=j,candidate_Pr=float(candidatePr),historical_Pr=float(historicalPr),candidate_thermal_diffusivity=float(rates[0]),historical_thermal_diffusivity=float(rates[1]),mixing_changes=bool(resolved));entry['relative_change']=float(rates[1]/rates[0]-1) if rates[0] else 0.;report['comparisons'].append(entry)
   if resolved:changed.append(entry)
   save()
 report.update(status='verified',stage='complete',historical_shear_interval_comparison_verified=True,historical_shear_changes_mixing_on_saved_interval=bool(changed),first_changed_endpoint=changed[0] if changed else None,changed_endpoint_node_pairs=len(changed),maximum_relative_thermal_change=max((abs(x['relative_change']) for x in changed),default=0.),maximum_independent_formula_error=float(maxerr),decision='Initialclampagreementdoesnotpersist.Historicalshearandcurrent-viscosityhistoryaredifferentmixingmodelsontheverifiedtrajectory.Admitonefixed-statehistorical-shearconditionalcomparison.' if changed else 'Allarchivedendpointsagree,butthisisnotanintervalidentityproof;retainthatlimitbeforebroaderphysicalinterpretation.',scope='Reuseoneacceptedcandidate900s43200sintervalandprecedingindependentlyreconstructedshear.No newroots/trajectories/ADorpressurework. Pointwiseconstitutiveratecomparison,noyetphysicalsolutionoradoptionclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','historical_shear_interval_comparison_verified','historical_shear_changes_mixing_on_saved_interval','first_changed_endpoint','maximum_relative_thermal_change','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
