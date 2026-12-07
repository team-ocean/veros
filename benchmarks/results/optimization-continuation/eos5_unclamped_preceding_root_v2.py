"""Compare two friction-history laws from one independently checked endpoint."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import json,hashlib,time as clock,traceback,sys,ast
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'eos5-unclamped-preceding-root-v2-specification.json';SPEC=json.loads(SP.read_text());sys.path.insert(0,SPEC['worktree']);sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps');p=Path(SPEC['configuration']['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==SPEC['configuration']['sha256'];fn=next(x for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='configure');exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),globals());configure('cpu')
import mpmath as mp
mp.mp.dps=80
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.prepared_column_native import prepare
from benchmarks.ad_demos.prepared_column_events import integrate_floored_history as candidate_event
from eos5_candidate_history_reference_v1 import reference_mapping as current_reference
from eos5_preceding_shear_reference_v2 import reference_mapping as preceding_reference
from eos5_jax_preceding_shear_events_v2 import integrate as preceding_event
from eos5_preceding_shear_ode_v1 import integrate as preceding_ode
from eos5_candidate_history_ode_v1 import integrate as full_law_ode
from eos5_physical_column_audit_v2 import audit_column
from eos5_column_reference_v2 import functions
import types,zipfile

OUT=B/'eos5-unclamped-preceding-root-v2-cpu';OUT.mkdir(exist_ok=False);START=clock.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],root_trials=[],native_conditionals=0,native_JVP_products=0,root_iterates=0,physical_roots=0,MP_event_references=0,MP_event_exponentials=0,MP_CN_solves=0,pressure_integrals=0,MP_work_density_evaluations=0,full_law_ODEs=0,new_AD=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=clock.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
label='common'
def snapshot(name,values):p=OUT/(label+'-'+name+'.npz');np.savez_compressed(p,**values);return ref(p)
def host_tree(values):return {k:np.asarray(v).copy() for k,v in values.items()}
try:
 checked(SPEC['producer'])
 for v in SPEC['sources']:checked(v)
 first=load(SPEC['first_step']);causal=load(SPEC['causal_history']);check(first['unclipped_first_physical_step_verified'] and causal['causal_history_compares_distinct_thermal_laws'],'verifiedcommoncausalendpoint');alignment=load(SPEC['alignment']);point=arrays(alignment['aligned_state']);selection=load(SPEC['selection']);profile=arrays(selection['selected']['profiles']);historical=load(SPEC['historical_parent']);settings=dict(historical['response_settings'],dt_mom=900.,dt_tracer=43200.);host0=arrays(first['inputs']);initial_means=arrays(first['accepted']);before=arrays(first['causal_history']);lagged_shear=initial_means['M'].copy();n=len(host0['h']);dt=L(900);tr=L(43200);weights=arrays(first['weights'])['weights'];report['common_initial']=first['causal_history'];report['lagged_shear']=snapshot('preceding-shear',dict(lagged_shear=lagged_shear));report['models']={}
 host0.update(high=before['high'],low=before['low'],energy=before['energy'],previous=before['previous_source'],mu=initial_means['input_mu'],kh=initial_means['input_kh']);debit=np.minimum(before['EKE'].astype(L),dt*point['eke_rate'].astype(L))*(1-8*L(np.finfo(float).eps));host0['eke_rate']=np.asarray(debit/dt,dtype=float);text=checked(SPEC['EOS_source']).read_text();G=functions(text,types.SimpleNamespace(asarray=lambda x:x,sqrt=mp.sqrt,log=mp.log,maximum=max));F=functions(text,np)
 for key in list(F):
  if key=='rho0' or (key.startswith('v') and key[1:].isdigit()):F[key]=L(F[key])
 for label in ('preceding_shear',):
  report['current_model']=label;report['root_trials']=[];host={k:v.copy() for k,v in host0.items()};args=tuple(jnp.asarray(host[k]) for k in host);report['inputs']=snapshot('physical-inputs',host)
  def selected_reference(v,energy0,data,s,bg,duration):
   if label=='preceding_shear':return preceding_reference(v,energy0,dict(data,lagged_shear=lagged_shear),s,bg,duration)
   return current_reference(v,energy0,data,s,bg,duration)
  audit_candidate=types.FunctionType(audit_column.__code__,dict(audit_column.__globals__,reference_mapping=selected_reference))
  def evaluate(q):
   values=list(args);values[2]=args[2]*jnp.exp(q[:n]);values[3]=jnp.concatenate((args[3][:-1]*jnp.exp(q[n:]),jnp.zeros(1,dtype=q.dtype)));cn,z,event_args=prepare(*values);event_args=list(event_args);event_args[7]=jnp.asarray(lagged_shear) if label=='preceding_shear' else event_args[7];event=(preceding_event if label=='preceding_shear' else candidate_event)(*event_args);out={key:event[key] for key in ('end','mean','mean_mu','mean_kh','heat')};out.update({key:z[key] for key in ('N','Nold','Nnew','M','Q','fraction','source0')});out.update(residual=jnp.concatenate((jnp.log(event['mean_mu']/values[2]),jnp.log(event['mean_kh'][:-1]/values[3][:-1]))),work=jnp.vdot(jnp.asarray(weights),z['N']*event['mean_kh']),cn_delta=cn['delta'],cn_high=cn['high'],cn_low=cn['low'],input_mu=values[2],input_kh=values[3],incoming_energy=values[9]);return out,event
  report['stage']='initial-mean-Jacobian-preconditioner';save();size=2*n-1;q=np.zeros(size);q0=jnp.zeros(size,dtype=jnp.float64)
  def product(x,seed):return jax.jvp(evaluate,(x,),(seed,),has_aux=True)
  product_map=jax.jit(product).lower(q0,q0).compile();columns=[];initial_out=None
  for j in range(size):
   out,tangent,event=product_map(q0,jnp.asarray(np.eye(size)[j]));jax.block_until_ready((out,tangent,event));out,tangent,event=host_tree(out),host_tree(tangent),host_tree(event);report['native_JVP_products']+=1;report['native_conditionals']+=1
   if initial_out is None:initial_out,initial_event=out,event;report['initial_conditional']=snapshot('initial-conditional',out);report['initial_event']=snapshot('initial-event',event)
   else:check(all(np.array_equal(out[k],initial_out[k]) for k in out),'sameinitialphysicalpointacrosspreconditionerproducts '+str(j))
   check(int(event['status'])==0 and bool(event['continuous_branch_certified']) and np.all(out['end']>0),'nativeinitialeventadmission '+str(j));columns.append(tangent['residual'])
  J=np.stack(columns,axis=-1);report['initial_Jacobian']=snapshot('initial-Jacobian',dict(J=J));report['initial_condition_inf']=float(np.linalg.cond(J,np.inf));save();compiled=jax.jit(evaluate).lower(q0).compile();previous=None;report['stage']='unclipped-physical-root';save()
  for request in range(1,17):
   if request==1:out,event=initial_out,initial_event
   else:
    out,event=compiled(jnp.asarray(q));jax.block_until_ready((out,event));out,event=host_tree(out),host_tree(event);report['native_conditionals']+=1
   report['root_iterates']+=1;err=float(np.max(abs(out['residual'])));cnwork=np.sum(weights.astype(L)*out['N'].astype(L)*out['input_kh'].astype(L));gap=abs(L(out['work'])-cnwork);flow=dt*(out['Q'].astype(L)@out['mean'].astype(L));source=dt*out['M'].astype(L)*out['mean_mu'].astype(L);bank=out['end'].astype(L)-host['energy'].astype(L)-flow-source-dt*host['eke_rate'].astype(L)+tr*out['input_kh'].astype(L)*out['N'].astype(L)+dt*out['heat'].astype(L);bound=500*L(np.finfo(float).eps)*np.max(host['energy'].astype(L)+source+dt*host['eke_rate'].astype(L)+np.maximum(flow,0));point_ref=snapshot('request-'+str(request),dict(q=q,**out));event_ref=snapshot('event-'+str(request),event);report['root_trials'].append(dict(request=request,root_residual=err,work_consistency_gap_J=float(gap),bank_error=float(np.max(abs(bank))),bank_bound=float(bound),point=point_ref,event=event_ref));save();check(int(event['status'])==0 and bool(event['continuous_branch_certified']) and np.all(out['end']>0),'nativephysicaleventadmission '+str(request));eligible=err<=1e-13 and gap<=L('.01') and np.max(abs(bank))<=bound
   if eligible and previous is not None and abs(L(out['work'])-previous)<=L('.01'):
    report.update(accepted=point_ref,accepted_event=event_ref,root_residual=err,tighter_work_change_J=float(abs(L(out['work'])-previous)));report['physical_roots']+=1;break
   previous=L(out['work']) if eligible else None;q=q-np.linalg.solve(J,out['residual'])
  else:raise AssertionError('Original16rootiteratecap')
  report['stage']='independent-full-law-trajectories';save();ODEs=[]
  for method in ('DOP853','RK45'):
   values,stats=(preceding_ode(host,out,method,SPEC['budget']['maximum_rhs_per_ODE'],lagged_shear=lagged_shear) if label=='preceding_shear' else full_law_ode(host,out,method,SPEC['budget']['maximum_rhs_per_ODE']));report['full_law_ODEs']+=1;comparisons=[]
   for key,true in values.items():
    difference=abs(out[key].astype(L)-true.astype(L));tolerance=L('1e-16')+L('1e-11')*abs(true.astype(L));comparisons.append(dict(moment=key,passed=bool(np.all(difference<=tolerance)),maximum_error=float(np.max(difference))));check(comparisons[-1]['passed'],'independentfull-law '+method+'/'+key)
   ODEs.append(dict(**stats,comparisons=comparisons,fields=snapshot('full-law-'+method,values)));report['independent_ODEs']=ODEs;save()
  report['stage']='independent-physical-audit';save();entry=dict(accepted=report['accepted'],accepted_event=report['accepted_event']);report['physical']=entry;carry=audit_candidate(entry,out,event,host,before,settings,profile,G,F,report,check,save,snapshot,arrays,SPEC['PE_recovery_bound_J'],label)
  report['models'][label]=dict(accepted=report['accepted'],accepted_event=report['accepted_event'],root_residual=report['root_residual'],root_iterates=len(report['root_trials']),root_trials=list(report['root_trials']),physical=entry,independent_ODEs=ODEs,inputs=report['inputs']);save()
 previous_comparison=load(SPEC['previous_comparison']);left=previous_comparison['models']['current_viscosity']['physical'];report['reused_current_model']=previous_comparison['models']['current_viscosity'];right=report['models']['preceding_shear']['physical'];report['preceding_minus_current_J']={key:right[key]-left[key] for key in ('mixing_work_J','dissipation_J','friction_credit_J','finite_enthalpy_change_J','nonlinear_pressure_conversion_J','physical_TKE_final_J')};report['mixing_difference_resolved_at_original_observer_precision']=abs(report['preceding_minus_current_J']['mixing_work_J'])>0.02
 check(report['root_iterates']<=16 and report['native_JVP_products']==7 and report['native_conditionals']<=22 and report['physical_roots']==1 and report['full_law_ODEs']==2 and report['MP_event_references']==1 and report['MP_event_exponentials']<=9 and report['MP_CN_solves']==4 and report['pressure_integrals']==8 and report['MP_work_density_evaluations']==12,'originalboundedtwomodelcomparison')
 report.update(status='verified',stage='complete',two_history_physical_solutions_verified=True,scope='Two history interpretations from the same independently energy-checked four-level endpoint. No finite-control prediction, time-convergence or global formulation choice claimed.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','current_model','two_history_physical_solutions_verified','root_iterates','native_conditionals','preceding_minus_current_J','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
