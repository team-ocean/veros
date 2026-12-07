"""Carried implicit mixing response and native reverse through two half steps."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import json,hashlib,time as clock,traceback,sys,ast
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'eos5-active-candidate-finite-v1-specification.json';SPEC=json.loads(SP.read_text());sys.path.insert(0,SPEC['worktree']);sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps');p=Path(SPEC['configuration']['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==SPEC['configuration']['sha256'];fn=next(x for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='configure');exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),globals());configure('cpu')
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
OUT=B/'eos5-active-candidate-finite-v1-cpu';OUT.mkdir(exist_ok=False);START=clock.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],cases=[],native_conditionals=0,physical_roots=0,MP_event_references=0,MP_event_exponentials=0,MP_CN_solves=0,pressure_integrals=0,MP_work_density_evaluations=0,new_AD=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=clock.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def snapshot(name,values):p=OUT/(name+'.npz');np.savez_compressed(p,**values);return ref(p)
def host_tree(values):return {k:np.asarray(v).copy() for k,v in values.items()}
try:
 checked(SPEC['producer'])
 for v in SPEC['sources']:checked(v)
 response=load(SPEC['implicit_response']);root=load(SPEC['candidate_root']);check(response['active_candidate_local_implicit_response_verified'] and root['active_candidate_native_physical_root_verified'],'candidatephysicalandimplicitprerequisites');host=arrays(root['inputs']);base=arrays(response['primal']);host.update(mu=base['input_mu'],kh=base['input_kh']);args=tuple(jnp.asarray(host[k]) for k in host);linear=arrays(response['implicit_solution']);prediction=arrays(response['implicit_fields']);J=linear['J'];qbeta=linear['qbeta'];weights=arrays(root['weights'])['weights'];n=len(host['mu']);base_error=L(base['work'])-L(root['candidate_mixing_work_J'])+L(root['physical']['independent_observer_work_error_J']);check(abs(base_error)<=L('.01'),'originalindependentcandidatebaselineworkprecision');native=load(SPEC['native_conditional']);ns=load(native['specification']);cn_parent=load(ns['native_CN']);cs=load(cn_parent['specification']);initial=arrays(cs['initial']);temporal=load(cs['temporal_result']);ts=load(temporal['specification']);historical=load(ts['historical_parent']);coarse=load(ts['coarse_result']);profile=arrays(coarse['selected_column']['profiles']);settings=dict(historical['response_settings'],dt_mom=900.,dt_tracer=43200.)
 with zipfile.ZipFile(checked(ts['archived_sources'])) as z:text=z.read('veros/core/density/gsw.py').decode()
 check(hashlib.sha256(text.encode()).hexdigest()==historical['provenance']['source_sha256']['veros/core/density/gsw.py'],'archivedindependentphysicalEOS');G=functions(text,types.SimpleNamespace(asarray=lambda x:x,sqrt=mp.sqrt,log=mp.log,maximum=max));F=functions(text,np)
 for key in list(F):
  if key=='rho0' or (key.startswith('v') and key[1:].isdigit()):F[key]=L(F[key])
 compiled=jax.jit(lambda q,beta:quantities(q,beta,args,jnp.asarray(weights))).lower(jnp.zeros(2*n-1),jnp.asarray(0.,dtype=jnp.float64)).compile();report['base_inputs']=snapshot('accepted-base-inputs',host);points={}
 for beta in (.001,-.001,.0003,-.0003):
  label=str(beta);entry=dict(beta=beta,trials=[]);report['cases'].append(entry);report['stage']='candidate-physical-trial-'+label;q=beta*qbeta;previous=None;save()
  for request in range(1,17):
   out,event=compiled(jnp.asarray(q),jnp.asarray(beta,dtype=jnp.float64));jax.block_until_ready((out,event));out,event=host_tree(out),host_tree(event);report['native_conditionals']+=1;err=float(np.max(abs(out['residual'])));cnwork=np.sum(weights.astype(L)*out['N'].astype(L)*out['input_kh'].astype(L));gap=abs(L(out['work'])-cnwork);dt=L(host['dt_mom']);tr=L(host['dt_tracer']);flow=dt*(out['Q'].astype(L)@out['mean'].astype(L));source=dt*out['M'].astype(L)*out['mean_mu'].astype(L);debit=dt*host['eke_rate'].astype(L);bank=out['end'].astype(L)-out['incoming_energy'].astype(L)-flow-source-debit+tr*out['input_kh'].astype(L)*out['N'].astype(L)+dt*out['heat'].astype(L);bound=500*L(np.finfo(float).eps)*np.max(out['incoming_energy'].astype(L)+source+debit+np.maximum(flow,0));point=snapshot('beta-'+label+'-request-'+str(request),dict(q=q,**out));trace=snapshot('beta-'+label+'-trace-'+str(request),event);entry['trials'].append(dict(request=request,root_residual=err,work_consistency_gap_J=float(gap),bank_error=float(np.max(abs(bank))),bank_bound=float(bound),point=point,event=trace));save();check(int(event['status'])==0 and bool(event['continuous_branch_certified']) and np.all(out['end']>0),'nativecandidatephysicaladmission '+label+'/'+str(request));eligible=err<=1e-13 and gap<=L('.01') and np.max(abs(bank))<=bound
   if eligible and previous is not None and abs(L(out['work'])-previous)<=L('.01'):
    entry.update(accepted=point,accepted_event=trace,root_residual=err,tighter_work_change_J=float(abs(L(out['work'])-previous)),native_conditionals=request);break
   previous=L(out['work']) if eligible else None;q=q-np.linalg.solve(J,out['residual'])
  else:raise AssertionError('Original16conditionalrootcap '+label)
  report['physical_roots']+=1;report['stage']='candidate-physical-audit-'+label;save();before={k:v.copy() for k,v in initial.items()};before.update(high=host['high'],low=host['low'],energy=out['incoming_energy'],previous_source=host['previous']);audit_host=dict(host,energy=out['incoming_energy']);audit_candidate(entry,out,event,audit_host,before,settings,profile,G,F,report,check,save,snapshot,arrays,SPEC['PE_recovery_bound_J'],'active-candidate-'+label);points[beta]=out
 report['stage']='candidate-physical-FD-Taylor-prediction';save();comparisons=[]
 for radius in (.001,.0003):
  for key in ('end','mean','mean_mu','mean_kh','heat','work','N','cn_delta'):
   estimate=(points[radius][key].astype(L)-points[-radius][key].astype(L))/(2*L(radius));true=prediction[key].astype(L);error=float(np.max(abs(estimate-true)));bound=1e-8+.002*float(np.max(abs(true)));comparisons.append(dict(radius=radius,field=key,error=error,bound=bound,passed=bool(error<=bound)));check(error<=bound,'originalcandidatephysicalFD '+str(radius)+'/'+key)
 report['physical_FD_comparisons']=comparisons;baseline=L(base['work']);slope=L(prediction['work']);roundoff=500*L(np.finfo(float).eps)*abs(baseline);orders=[];predictions=[]
 for sign in (1,-1):
  errors=[abs(L(points[sign*r]['work'])-baseline-L(sign*r)*slope) for r in (.001,.0003)];resolved=all(x>roundoff for x in errors);order=float(np.log(errors[0]/errors[1])/np.log(L(.001)/L(.0003))) if resolved else None;orders.append(dict(sign=sign,remainders_J=list(map(float,errors)),roundoff_floor_J=float(roundoff),resolved=bool(resolved),order=order,passed=bool(resolved and order>=1.8)));check(resolved and order>=1.8,'originalcandidatephysicalTaylor '+str(sign))
  for radius in (.001,.0003):
   beta=sign*radius;actual=L(points[beta]['work'])-baseline;predicted=L(beta)*slope;relative=abs(actual-predicted)/abs(predicted);predictions.append(dict(beta=beta,actual_change_J=float(actual),predicted_change_J=float(predicted),relative_error=float(relative),passed=bool(relative<=L('.1'))));check(relative<=L('.1'),'originalcandidateusefulphysicalprediction '+str(beta))
 report.update(Taylor_orders=orders,finite_predictions=predictions);check(report['native_conditionals']<=64 and report['physical_roots']==4 and report['MP_event_references']==4 and report['MP_event_exponentials']<=228 and report['MP_CN_solves']==16 and report['pressure_integrals']==112 and report['MP_work_density_evaluations']==208,'boundedcandidatefinitephysicalwork');report.update(status='verified',stage='complete',active_candidate_finite_physical_prediction_verified=True,scope='Sameactualactivecolumnconditionalwithactualincominghistory,explicitphysical-viscosityhistorylaw,originalsigned.001/.0003incomingTKElogcontrol. Fourindependentlyauditedphysicalroots,originalFD/Taylor/usefulpredictionpassed. Matched-timeupdated-historyresponseaccuracyremainsrequired;defaultnativeformulaanditsrecordedsuccesses/failuresunchanged.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','active_candidate_finite_physical_prediction_verified','native_conditionals','physical_roots','Taylor_orders','finite_predictions','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
