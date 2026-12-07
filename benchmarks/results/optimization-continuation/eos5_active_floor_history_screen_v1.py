"""Compare history conventions at archived active-column states."""
from pathlib import Path
import json,hashlib,time,traceback,sys
import numpy as np
sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
import mpmath as mp
from eos5_column_reference_v2 import exact
mp.mp.dps=80
B=Path(__file__).resolve().parent;SP=B/'eos5-active-floor-history-screen-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-active-floor-history-screen-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],new_native_calls=0,new_roots=0,new_trajectories=0,new_AD=0,new_MP_integrations=0,scalar_node_comparisons=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {k:z[k] for k in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
try:
 checked(SPEC['producer'])
 for v in SPEC['sources']:checked(v)
 r=load(SPEC['native_conditional']);check(r['native_composed_conditional_verified'],'independentlyverifiednativeactivecolumn');host=arrays(r['inputs']);z=arrays(r['fields']['prepared']);event=arrays(r['fields']['event']);check(int(event['status'])==0 and bool(event['continuous_branch_certified']),'certifiednativebranchpath');count=int(event['segment_count']);n=len(z['N']);check(n==14 and 0<count<=32,'boundedarchivedcolumn');N=list(map(exact,z['N']));previous=list(map(exact,host['previous']));ck=exact(host['ck']);floor=exact(host['mu_floor']);fraction=exact(z['fraction']);eps=exact(1e-12);a=[ck*mp.sqrt(2/x) for x in N];states=[('initial',host['energy'])]+[('endpoint-'+str(i),event['energy_path'][i]) for i in range(1,count+1)]+[('segment-probe-'+str(i),(event['energy_path'][i]+event['energy_path'][i+1])/2) for i in range(count)];report.update(archived_segments=count,maximum_node_comparisons=len(states)*n,inputs=r['inputs'],prepared=r['fields']['prepared'],event=r['fields']['event'],previous_nonzero_nodes=int(np.count_nonzero(host['previous'])));save();difference=None;maximum_formula_error=mp.mpf(0)
 for label,energy in states:
  for j in range(n):
   E=exact(energy[j]);raw=a[j]*E;native_Ri=N[j]/max(previous[j]/max(eps,raw),eps);candidate_Ri=N[j]/max(previous[j]/max(floor,raw),eps);native_Pr=max(mp.mpf(1),min(mp.mpf(10),exact(6.6)*native_Ri));candidate_Pr=max(mp.mpf(1),min(mp.mpf(10),exact(6.6)*candidate_Ri));profile=exact(host['bg'][j]);native_thermal=raw/native_Pr;candidate_thermal=raw/candidate_Pr;native_kh=fraction*profile+(1-fraction)*native_thermal if native_thermal<profile else native_thermal;candidate_kh=fraction*profile+(1-fraction)*candidate_thermal if candidate_thermal<profile else candidate_thermal
   if j==n-1:native_kh=candidate_kh=mp.mpf(0)
   # A separate vector arithmetic path checks the candidate calculation.
   raw_ld=L(host['ck'])*np.sqrt(L(2)/L(z['N'][j]))*L(energy[j]);shear_ld=L(host['previous'][j])/max(L(host['mu_floor']),raw_ld);Pr_ld=np.clip(L(6.6)*L(z['N'][j])/max(shear_ld,L(1e-12)),L(1),L(10));thermal_ld=raw_ld/Pr_ld;kh_ld=L(z['fraction'])*L(host['bg'][j])+(1-L(z['fraction']))*thermal_ld if thermal_ld<L(host['bg'][j]) else thermal_ld
   if j==n-1:kh_ld=L(0)
   err=abs(exact(kh_ld)-candidate_kh);bound=mp.mpf('1e-16')+mp.mpf('1e-11')*abs(candidate_kh);maximum_formula_error=max(maximum_formula_error,err);check(err<=bound,'independentcandidateformula '+label+'/'+str(j));report['scalar_node_comparisons']+=1
   if abs(candidate_kh-native_kh)>mp.mpf('1e-13')*max(abs(candidate_kh),abs(native_kh),mp.mpf('1e-30')):
    difference=dict(state=label,node=j,energy=float(E),N=float(N[j]),previous_source=float(previous[j]),raw_viscosity=float(raw),physical_viscosity=float(max(floor,raw)),native_Pr=float(native_Pr),candidate_Pr=float(candidate_Pr),native_thermal_diffusivity=float(native_kh),candidate_thermal_diffusivity=float(candidate_kh),relative_diffusivity_change=float((candidate_kh-native_kh)/native_kh),maximum_independent_formula_error=float(maximum_formula_error));break
  if difference is not None:break
 report.update(status='verified',stage='complete',active_history_branch_screen_verified=True,candidate_changes_saved_mixing_law=difference is not None,counterexample=difference,maximum_independent_formula_error=float(maximum_formula_error),scope='Onearchivedindependentlyverifiedactive-mixingcolumnconditional,actualhistoryretained. A changedrateisacounterexampletolawidentityandprecludesinheritingtheoldphysicalroot/response. Pointagreementalonewouldnotproveintervalidentityorbroadercandidateaccuracy. Defaultformulaandallpriorresultsunchanged.',decision='Achangedcandidatephysicalrootisrequiredbeforeextendingtheactive-columnresponseclaim.' if difference else 'Nochangefoundatthesavedpoints;intervalproofisrequiredbeforereusingpriorphysicalresponseevidence.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','active_history_branch_screen_verified','candidate_changes_saved_mixing_law','counterexample','scalar_node_comparisons','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
