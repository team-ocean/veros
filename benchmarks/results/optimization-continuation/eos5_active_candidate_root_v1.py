"""Carried implicit mixing response and native reverse through two half steps."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import json,hashlib,time as clock,traceback,sys,ast
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'eos5-active-candidate-root-v1-specification.json';SPEC=json.loads(SP.read_text());sys.path.insert(0,SPEC['worktree']);sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps');p=Path(SPEC['configuration']['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==SPEC['configuration']['sha256'];fn=next(x for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='configure');exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),globals());configure('cpu')
import mpmath as mp
mp.mp.dps=80
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.prepared_column_native import prepare
from eos5_jax_candidate_history_events_v1 import integrate as candidate_event
from eos5_candidate_history_reference_v1 import reference_mapping
from eos5_candidate_history_ode_v1 import integrate as full_law_ode
from eos5_physical_column_audit_v2 import audit_column
from eos5_column_reference_v2 import functions
import types,zipfile
audit_candidate=types.FunctionType(audit_column.__code__,dict(audit_column.__globals__,reference_mapping=reference_mapping))
OUT=B/'eos5-active-candidate-root-v1-cpu';OUT.mkdir(exist_ok=False);START=clock.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],root_trials=[],native_conditionals=0,physical_roots=0,MP_event_references=0,MP_event_exponentials=0,MP_CN_solves=0,pressure_integrals=0,MP_work_density_evaluations=0,full_law_ODEs=0,new_AD=0)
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
 screen=load(SPEC['branch_screen']);check(screen['active_history_branch_screen_verified'] and screen['candidate_changes_saved_mixing_law'],'resolvedchangedcandidateconstitutivelaw');native=load(SPEC['native_conditional']);implicit=load(SPEC['old_implicit']);check(native['native_composed_conditional_verified'] and implicit['native_local_implicit_response_verified'],'verifiedoldphysicalpointandpreconditioner');host=arrays(native['inputs']);n=len(host['h']);args=tuple(jnp.asarray(host[k]) for k in host);J=arrays(implicit['implicit_solution'])['J'];ad=load(SPEC['native_AD']);weights=arrays(ad['direction'])['work_weights'];report['inputs']=native['inputs'];report['weights']=snapshot('work-weights',dict(weights=weights));ns=load(native['specification']);cn_parent=load(ns['native_CN']);cs=load(cn_parent['specification']);before=arrays(cs['initial']);temporal=load(cs['temporal_result']);ts=load(temporal['specification']);historical=load(ts['historical_parent']);coarse=load(ts['coarse_result']);profile=arrays(coarse['selected_column']['profiles']);settings=dict(historical['response_settings'],dt_mom=900.,dt_tracer=43200.);check(np.array_equal(before['energy'].astype(float),host['energy']) and np.array_equal(before['previous_source'].astype(float),host['previous']),'actualincomingphysicalhistoryretained')
 with zipfile.ZipFile(checked(ts['archived_sources'])) as z:text=z.read('veros/core/density/gsw.py').decode()
 check(hashlib.sha256(text.encode()).hexdigest()==historical['provenance']['source_sha256']['veros/core/density/gsw.py'],'archivedindependentphysicalEOS');G=functions(text,types.SimpleNamespace(asarray=lambda x:x,sqrt=mp.sqrt,log=mp.log,maximum=max));F=functions(text,np)
 for key in list(F):
  if key=='rho0' or (key.startswith('v') and key[1:].isdigit()):F[key]=L(F[key])
 def evaluate(q):
  values=list(args);values[2]=args[2]*jnp.exp(q[:n]);values[3]=jnp.concatenate((args[3][:-1]*jnp.exp(q[n:]),jnp.zeros(1,dtype=q.dtype)));cn,z,event_args=prepare(*values);event=candidate_event(*event_args);out={key:event[key] for key in ('end','mean','mean_mu','mean_kh','heat')};out.update({key:z[key] for key in ('N','Nold','Nnew','M','Q','fraction','source0')});out.update(residual=jnp.concatenate((jnp.log(event['mean_mu']/values[2]),jnp.log(event['mean_kh'][:-1]/values[3][:-1]))),work=jnp.vdot(jnp.asarray(weights),z['N']*event['mean_kh']),cn_delta=cn['delta'],cn_high=cn['high'],cn_low=cn['low'],input_mu=values[2],input_kh=values[3],incoming_energy=values[9]);return out,event
 report['stage']='candidate-physical-root';save();compiled=jax.jit(evaluate).lower(jnp.zeros(2*n-1)).compile();q=np.zeros(2*n-1);previous=None
 for request in range(1,17):
  out,event=compiled(jnp.asarray(q));jax.block_until_ready((out,event));out,event=host_tree(out),host_tree(event);report['native_conditionals']+=1;err=float(np.max(abs(out['residual'])));cnwork=np.sum(weights.astype(L)*out['N'].astype(L)*out['input_kh'].astype(L));gap=abs(L(out['work'])-cnwork);dt=L(host['dt_mom']);tr=L(host['dt_tracer']);flow=dt*(out['Q'].astype(L)@out['mean'].astype(L));source=dt*out['M'].astype(L)*out['mean_mu'].astype(L);debit=dt*host['eke_rate'].astype(L);bank=out['end'].astype(L)-host['energy'].astype(L)-flow-source-debit+tr*out['input_kh'].astype(L)*out['N'].astype(L)+dt*out['heat'].astype(L);bound=500*L(np.finfo(float).eps)*np.max(host['energy'].astype(L)+source+debit+np.maximum(flow,0));point=snapshot('request-'+str(request),dict(q=q,**out));trace=snapshot('trace-'+str(request),event);report['root_trials'].append(dict(request=request,root_residual=err,work_consistency_gap_J=float(gap),bank_error=float(np.max(abs(bank))),bank_bound=float(bound),point=point,event=trace));save();check(int(event['status'])==0 and bool(event['continuous_branch_certified']) and np.all(out['end']>0),'nativecandidatebranchadmission '+str(request));eligible=err<=1e-13 and gap<=L('.01') and np.max(abs(bank))<=bound
  if eligible and previous is not None and abs(L(out['work'])-previous)<=L('.01'):
   report.update(accepted=point,accepted_event=trace,root_residual=err,tighter_work_change_J=float(abs(L(out['work'])-previous)),physical_roots=1);break
  previous=L(out['work']) if eligible else None;q=q-np.linalg.solve(J,out['residual'])
 else:raise AssertionError('Original16conditionalrootcap')
 report['stage']='independent-full-law-trajectories';save();ODEs=[]
 for method in ('DOP853','RK45'):
  values,stats=full_law_ode(host,out,method,SPEC['budget']['maximum_rhs_per_ODE']);report['full_law_ODEs']+=1;comparisons=[]
  for key,true in values.items():
   difference=abs(out[key].astype(L)-true.astype(L));tolerance=L('1e-16')+L('1e-11')*abs(true.astype(L));comparisons.append(dict(moment=key,passed=bool(np.all(difference<=tolerance)),maximum_error=float(np.max(difference))));check(comparisons[-1]['passed'],'independentfull-law '+method+'/'+key)
  ODEs.append(dict(**stats,comparisons=comparisons,fields=snapshot('full-law-'+method,values)));report['independent_ODEs']=ODEs;save()
 report['stage']='independent-physical-audit';save();entry=dict(accepted=report['accepted'],accepted_event=report['accepted_event']);report['physical']=entry;audit_candidate(entry,out,event,host,before,settings,profile,G,F,report,check,save,snapshot,arrays,SPEC['PE_recovery_bound_J'],'active-candidate');old=arrays(implicit['primal']);report.update(candidate_mixing_work_J=float(out['work']),old_native_mixing_work_J=float(old['work']),conditional_work_change_J=float(L(out['work'])-L(old['work'])),event_segments=int(event['segment_count']));check(report['native_conditionals']<=16 and report['physical_roots']==1 and report['full_law_ODEs']==2 and report['MP_event_references']==1 and report['MP_event_exponentials']<=57 and report['MP_CN_solves']==4 and report['pressure_integrals']==28 and report['MP_work_density_evaluations']==52,'boundedonecandidatephysicalroot');report.update(status='verified',stage='complete',active_candidate_native_physical_root_verified=True,scope='Sameactualactive170E54Scolumnandcapturedincomingsecond-halfhistory,explicitphysical-viscositynormalizercandidate. Nativecertifiedeventrootplusindependentfull-lawDOP853/RK45and80digitevent/CN/pressure/source/energy/workchecks. OldJacobianusedonlyasrootpreconditioner. Candidatecontrolresponse/first-halfcarry/matched-time/fullVerosstep/defaultpolicyremainunverified;oldnativecases/failuresretained.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','active_candidate_native_physical_root_verified','native_conditionals','physical_roots','root_residual','event_segments','conditional_work_change_J','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
