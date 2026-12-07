"""Carried implicit mixing response and native reverse through two half steps."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import json,hashlib,time as clock,traceback,sys,ast
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'eos5-active-candidate-time-v1-specification.json';SPEC=json.loads(SP.read_text());sys.path.insert(0,SPEC['worktree']);sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps');p=Path(SPEC['configuration']['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==SPEC['configuration']['sha256'];fn=next(x for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='configure');exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),globals());configure('cpu')
import mpmath as mp
mp.mp.dps=80
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.prepared_column_native import prepare
from eos5_jax_candidate_response_v1 import quantities
from eos5_candidate_history_reference_v1 import reference_mapping
from eos5_candidate_history_ode_v1 import integrate as full_law_ode
from eos5_physical_column_audit_v2 import audit_column
from eos5_column_reference_v2 import functions
import types,zipfile
audit_candidate=types.FunctionType(audit_column.__code__,dict(audit_column.__globals__,reference_mapping=reference_mapping))
OUT=B/'eos5-active-candidate-time-v1-cpu';OUT.mkdir(exist_ok=False);START=clock.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],cases=[],native_conditionals=0,physical_roots=0,MP_event_references=0,MP_event_exponentials=0,MP_CN_solves=0,pressure_integrals=0,MP_work_density_evaluations=0,new_AD=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=clock.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def snapshot(name,values):p=OUT/(name+'.npz');np.savez_compressed(p,**values);return ref(p)
def host_tree(values):return {k:np.asarray(v).copy() for k,v in values.items()}

class ScientificStop(Exception):pass
try:
 checked(SPEC['producer'])
 for v in SPEC['sources']:checked(v)
 finite=load(SPEC['coarse_finite']);response=load(SPEC['implicit_response']);root=load(SPEC['candidate_root']);check(finite['active_candidate_finite_physical_prediction_verified'] and response['active_candidate_local_implicit_response_verified'],'verifiedcandidatefiniteprediction');host0=arrays(finite['base_inputs']);base=arrays(root['accepted']);J=arrays(response['implicit_solution'])['J'];n=len(host0['mu']);names=tuple(host0);native=load(SPEC['native_conditional']);ns=load(native['specification']);cn_parent=load(ns['native_CN']);cs=load(cn_parent['specification']);initial=arrays(cs['initial']);temporal=load(cs['temporal_result']);ts=load(temporal['specification']);historical=load(ts['historical_parent']);coarse=load(ts['coarse_result']);profile=arrays(coarse['selected_column']['profiles']);s0=historical['response_settings'];rho=L(host0['rho0']);area=L(profile['area_t']);kb=int(profile['kbot'])-1;power=profile['eke_diss_iw'][kb:].astype(L);check(np.all(power>=0),'unchangednonnegativecapturedEKEpower');weights=np.asarray(rho*area*host0['width'].astype(L)*L(21600),dtype=float);keys=('mixing_work_J','dissipation_J','friction_credit_J','finite_enthalpy_change_J','nonlinear_pressure_conversion_J','physical_TKE_final_J');coarse_metrics={0.:{k:root['physical'][k] for k in keys}};coarse_points={0.:base}
 for c in finite['cases']:
  if c['beta'] in (.001,-.001):coarse_metrics[c['beta']]={k:c[k] for k in keys};coarse_points[c['beta']]=arrays(c['accepted'])
 with zipfile.ZipFile(checked(ts['archived_sources'])) as z:text=z.read('veros/core/density/gsw.py').decode()
 check(hashlib.sha256(text.encode()).hexdigest()==historical['provenance']['source_sha256']['veros/core/density/gsw.py'],'archivedindependentphysicalEOS');G=functions(text,types.SimpleNamespace(asarray=lambda x:x,sqrt=mp.sqrt,log=mp.log,maximum=max));F=functions(text,np)
 for key in list(F):
  if key=='rho0' or (key.startswith('v') and key[1:].isdigit()):F[key]=L(F[key])
 def physical(q,args,weight):return quantities(q,jnp.asarray(0.,dtype=q.dtype),args,weight)
 sample=dict(host0,dt_mom=np.asarray(450.),dt_tracer=np.asarray(21600.));compiled=jax.jit(physical).lower(jnp.zeros(2*n-1),tuple(jnp.asarray(sample[k]) for k in names),jnp.asarray(weights)).compile();fine_metrics={};report['response_decisions']=[];report['allocation_decisions']=[]
 for beta in (0.,.001,-.001):
  coarse_point=coarse_points[beta];before={k:v.copy() for k,v in initial.items()};before.update(high=host0['high'].copy(),low=host0['low'].copy(),energy=coarse_point['incoming_energy'].copy(),previous_source=host0['previous'].copy());mu_guess=coarse_point['input_mu'].copy();kh_guess=coarse_point['input_kh'].copy();case=dict(beta=beta,halves=[]);report['cases'].append(case);save()
  for phase in (1,2):
   label=str(beta)+'-half-'+str(phase);debit=np.minimum(before['EKE'].astype(L),L(450)*power)*(1-8*L(np.finfo(float).eps));rate=np.asarray(debit/L(450),dtype=float);host=dict(host0,high=before['high'],low=before['low'],mu=mu_guess,kh=kh_guess,energy=np.asarray(before['energy'],dtype=float),previous=np.asarray(before['previous_source'],dtype=float),eke_rate=rate,dt_mom=np.asarray(450.),dt_tracer=np.asarray(21600.));args=tuple(jnp.asarray(host[k]) for k in names);settings=dict(s0,dt_mom=450.,dt_tracer=21600.);entry=dict(phase=phase,initial=snapshot('case-'+label+'-initial',before),inputs=snapshot('case-'+label+'-inputs',host),trials=[]);case['halves'].append(entry);q=np.zeros(2*n-1);previous=None;report['stage']='candidate-fine-root-'+label;save()
   for request in range(1,17):
    out,event=compiled(jnp.asarray(q),args,jnp.asarray(weights));jax.block_until_ready((out,event));out,event=host_tree(out),host_tree(event);report['native_conditionals']+=1;err=float(np.max(abs(out['residual'])));cnwork=np.sum(weights.astype(L)*out['N'].astype(L)*out['input_kh'].astype(L));gap=abs(L(out['work'])-cnwork);dt=L(host['dt_mom']);tr=L(host['dt_tracer']);flow=dt*(out['Q'].astype(L)@out['mean'].astype(L));source=dt*out['M'].astype(L)*out['mean_mu'].astype(L);bank=out['end'].astype(L)-out['incoming_energy'].astype(L)-flow-source-dt*host['eke_rate'].astype(L)+tr*out['input_kh'].astype(L)*out['N'].astype(L)+dt*out['heat'].astype(L);bound=500*L(np.finfo(float).eps)*np.max(out['incoming_energy'].astype(L)+source+dt*host['eke_rate'].astype(L)+np.maximum(flow,0));point=snapshot('case-'+label+'-request-'+str(request),dict(q=q,**out));trace=snapshot('case-'+label+'-trace-'+str(request),event);entry['trials'].append(dict(request=request,root_residual=err,work_consistency_gap_J=float(gap),bank_error=float(np.max(abs(bank))),bank_bound=float(bound),point=point,event=trace));save();check(int(event['status'])==0 and bool(event['continuous_branch_certified']) and np.all(out['end']>0),'candidatefinephysicaladmission '+label+'/'+str(request));eligible=err<=1e-13 and gap<=L('.01') and np.max(abs(bank))<=bound
    if eligible and previous is not None and abs(L(out['work'])-previous)<=L('.01'):
     entry.update(accepted=point,accepted_event=trace,root_residual=err,tighter_work_change_J=float(abs(L(out['work'])-previous)),native_conditionals=request);break
    previous=L(out['work']) if eligible else None;q=q-np.linalg.solve(J,out['residual'])
   else:raise AssertionError('Original16conditionalrootcap '+label)
   report['physical_roots']+=1;report['stage']='candidate-fine-audit-'+label;save();before=audit_candidate(entry,out,event,host,before,settings,profile,G,F,report,check,save,snapshot,arrays,SPEC['PE_recovery_bound_J'],'candidate-fine-'+label);mu_guess=out['input_mu'].copy();kh_guess=out['input_kh'].copy()
  check(float(before['elapsed_source'])==float(initial['elapsed_source'])+900 and float(before['elapsed_tracer'])==float(initial['elapsed_tracer'])+43200,'matchedphysicalclocks '+str(beta));totals={k:case['halves'][-1][k] if k=='physical_TKE_final_J' else sum(h[k] for h in case['halves']) for k in keys};case['fine_totals_J']=totals;fine_metrics[beta]=totals;differences={k:totals[k]-coarse_metrics[beta][k] for k in keys};allowance=3*SPEC['PE_recovery_bound_J'];passed=all(abs(x)+allowance<=SPEC['allocation_budget_J'] for x in differences.values());missed=any(abs(x)-allowance>SPEC['allocation_budget_J'] for x in differences.values());check(passed or missed,'resolvedcandidatephysicalallocationdecision '+str(beta));report['allocation_decisions'].append(dict(beta=beta,differences_J=differences,allowance_J=allowance,budget_J=SPEC['allocation_budget_J'],passed=bool(passed)));save()
  if missed:report.update(status='verified',stage='complete',active_candidate_matched_time_response_verified=False,scientific_miss='Original frozen allocation budget missed at beta '+str(beta));raise ScientificStop()
  if beta!=0:
   fine_change=L(totals['mixing_work_J'])-L(fine_metrics[0.]['mixing_work_J']);coarse_change=L(coarse_metrics[beta]['mixing_work_J'])-L(coarse_metrics[0.]['mixing_work_J']);shift=fine_change-coarse_change;allowance=6*SPEC['PE_recovery_bound_J'];passed=bool(abs(shift)+allowance<=SPEC['response_budget_J']);missed=bool(abs(shift)-allowance>SPEC['response_budget_J']);check(passed or missed,'resolvedcandidatephysicalresponsedecision '+str(beta));report['response_decisions'].append(dict(beta=beta,coarse_change_J=float(coarse_change),fine_change_J=float(fine_change),shift_J=float(shift),allowance_J=allowance,budget_J=SPEC['response_budget_J'],passed=passed));save()
   if missed:report.update(status='verified',stage='complete',active_candidate_matched_time_response_verified=False,scientific_miss='Original frozen response budget missed at beta '+str(beta));raise ScientificStop()
 check(report['native_conditionals']<=96 and report['physical_roots']==6 and report['MP_event_references']==6 and report['MP_event_exponentials']<=342 and report['MP_CN_solves']==24 and report['pressure_integrals']==168 and report['MP_work_density_evaluations']==312,'boundedcandidatematchedtimephysicalwork');report.update(status='verified',stage='complete',active_candidate_matched_time_response_verified=True)
except ScientificStop:pass
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP),scope='Sameactualactive-columnincomingstateandoriginalbeta0/+.001/-.001TKEcontrol,one900s43200sintervalversustwo450s21600sintervals,allCN/TKE/EKE/sourcehistory/clocksadvanced. Separatephysical-viscosityhistorycandidate. Originalfrozenallocation/responsebudgetsandPEallowancesretained. A passingpairedscreenisnotcontinuum,wholeVerosstep,globalorlonger-horizonvalidation.');save()
print(json.dumps({k:report.get(k) for k in ('status','stage','active_candidate_matched_time_response_verified','scientific_miss','native_conditionals','physical_roots','response_decisions','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
