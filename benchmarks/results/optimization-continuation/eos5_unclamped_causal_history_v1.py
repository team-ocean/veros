"""Interpret stored friction against the independent preceding CN shear."""
from pathlib import Path
import json,hashlib,time,traceback,sys
import numpy as np
sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
import mpmath as mp
from eos5_column_reference_v2 import exact
mp.mp.dps=80
B=Path(__file__).resolve().parent;SP=B/'eos5-unclamped-causal-history-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-unclamped-causal-history-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],comparisons=[],new_roots=0,new_native_calls=0,new_trajectories=0,new_AD=0,new_pressure_integrals=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {k:z[k] for k in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def snapshot(name,values):p=OUT/(name+'.npz');np.savez_compressed(p,**values);return ref(p)
try:
 checked(SPEC['producer']);root=load(SPEC['physical_step']);check(root['unclipped_first_physical_step_verified'],'independentlyverifiedfirstphysicalstep');host=arrays(root['inputs']);out=arrays(root['accepted']);carry=arrays(root['causal_history']);n=len(host['h']);eps=exact(np.finfo(float).eps);M=[];rows=[]
 for j in range(n-1):
  du=(exact(host['high'][2,j+1])+exact(host['low'][2,j+1])-exact(host['high'][2,j])-exact(host['low'][2,j]))+(exact(out['cn_delta'][2,j+1])-exact(out['cn_delta'][2,j]))/2;dv=(exact(host['high'][3,j+1])+exact(host['low'][3,j+1])-exact(host['high'][3,j])-exact(host['low'][3,j]))+(exact(out['cn_delta'][3,j+1])-exact(out['cn_delta'][3,j]))/2;M.append((du*du+dv*dv)/exact(host['d'][j])**2)
 M.append(mp.mpf(0));changed=[]
 for j in range(n):
  source=exact(carry['previous_source'][j]);expected=M[j]*exact(out['mean_mu'][j]);bound=500*eps*max(abs(source),abs(expected));check(abs(source-expected)<=bound if bound else source==expected,'owncausalfrictionlineage '+str(j));N=exact(out['Nnew'][j]);E=exact(carry['energy'][j]);raw=exact(host['ck'])*mp.sqrt(2/N)*E;mu=max(exact(host['mu_floor']),raw);candidatePr=max(1,min(10,exact(6.6)*N/max(source/mu,exact(1e-12))));historicalPr=max(1,min(10,exact(6.6)*N/max(M[j],exact(1e-12))));candidate=raw/candidatePr;historical=raw/historicalPr
  if j==n-1:candidate=historical=mp.mpf(0)
  differs=abs(candidate-historical)>mp.mpf('1e-13')*max(abs(candidate),abs(historical),mp.mpf('1e-30'));row=dict(node=j,candidate_Pr=float(candidatePr),historical_Pr=float(historicalPr),candidate_raw_thermal_diffusivity=float(candidate),historical_raw_thermal_diffusivity=float(historical),raw_thermal_rates_differ=bool(differs),previous_mean_viscosity=float(out['mean_mu'][j]),current_viscosity=float(mu),both_above_background=bool(min(candidate,historical)>exact(host['bg'][j])));rows.append(row)
  if differs:changed.append(j)
 report.update(status='verified',stage='complete',unclipped_causal_history_checked=True,nodes=rows,causal_history_compares_distinct_thermal_laws=bool(changed),changed_nodes=changed,independent_historical_shear=snapshot('80digit-own-historical-shear',dict(shear=np.array(list(map(str,M))))),decision='Use the own reconstructed preceding shear for the next fixed-state physical comparison.' if changed else 'Own next-step history is thermally indistinguishable at this start; compare the two explicitly labelled recorded-stress/current-viscosity interpretations on the original aligned native-history interval, rather than claim an exact previous-shear comparison there.',scope='OwncausalCNhistoryfromtheverifiednewcolumnstep,diagnosedatitsendpointNnewandTKEbeforeanothermeansolve.Rawthermalcomparisononly;futurefundingandphysicalsolutionsremainunverified.No full3Dhistoricalshearclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','unclipped_causal_history_checked','causal_history_compares_distinct_thermal_laws','nodes','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
