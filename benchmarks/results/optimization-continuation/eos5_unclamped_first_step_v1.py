"""Carried implicit mixing response and native reverse through two half steps."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import json,hashlib,time as clock,traceback,sys,ast
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'eos5-unclamped-first-step-v1-specification.json';SPEC=json.loads(SP.read_text());sys.path.insert(0,SPEC['worktree']);sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps');p=Path(SPEC['configuration']['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==SPEC['configuration']['sha256'];fn=next(x for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='configure');exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),globals());configure('cpu')
import mpmath as mp
mp.mp.dps=80
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.prepared_column_native import prepare
from benchmarks.ad_demos.prepared_column_events import integrate_floored_history as candidate_event
from eos5_candidate_history_reference_v1 import reference_mapping
from eos5_candidate_history_ode_v1 import integrate as full_law_ode
from eos5_physical_column_audit_v2 import audit_column
from eos5_column_reference_v2 import functions
import types,zipfile
audit_candidate=types.FunctionType(audit_column.__code__,dict(audit_column.__globals__,reference_mapping=reference_mapping))
OUT=B/'eos5-unclamped-first-step-v1-cpu';OUT.mkdir(exist_ok=False);START=clock.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],root_trials=[],native_conditionals=0,native_JVP_products=0,root_iterates=0,physical_roots=0,MP_event_references=0,MP_event_exponentials=0,MP_CN_solves=0,pressure_integrals=0,MP_work_density_evaluations=0,full_law_ODEs=0,new_AD=0)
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
 selection=load(SPEC['selection']);alignment=load(SPEC['alignment']);check(alignment['unclamped_time_alignment_verified'] and alignment['unclipped_physical_column_admitted'],'alignedactualunclippedcolumnadmitted');point=arrays(alignment['aligned_state']);profile=arrays(selection['selected']['profiles']);historical=load(SPEC['historical_parent']);settings=dict(historical['response_settings'],dt_mom=900.,dt_tracer=43200.);check(settings['tke_mxl_choice']==2 and settings['enable_Prandtl_tke'] and settings['enable_eke'] and not settings['enable_idemix'] and not settings['enable_partial_cells'] and not settings['enable_tke_positive_diffusion'],'sameprescribedconstitutivephysicalscope');n=len(point['h']);check(n==4,'selectedactualfourwetlevelgeometry');kb=int(profile['kbot'])-1;dt=L(900);tr=L(43200);width=point['d'].copy();width[-1]/=2;bg=np.maximum(settings['kappaH_min'],(.8+1.05/settings['pi']*np.arctan((-point['zw']-2500.)/222.2))*1e-4);bg[-1]=0;raw=settings['c_k']*np.sqrt(2*point['energy']/point['N'])*np.sqrt(point['energy']);mu=np.maximum(settings['kappaM_min'],raw);Pr=np.clip(6.6*point['N']/np.maximum(point['previous_source']/mu,1e-12),1,10);kh=np.maximum(bg,raw/Pr);kh[-1]=0;debit=np.minimum(point['EKE'].astype(L),dt*point['eke_rate'].astype(L))*(1-8*L(np.finfo(float).eps));rate=np.asarray(debit/dt,dtype=float);high=np.stack([point[k] for k in ('T','S','U','V')]);host=dict(high=high,low=np.zeros_like(high),mu=mu,kh=kh,h=point['h'],d=point['d'],pressure=np.abs(point['zt']),width=width,bg=bg,energy=point['energy'],previous=point['previous_source'],eke_rate=rate,dt_mom=np.asarray(900.),dt_tracer=np.asarray(43200.),gravity=np.asarray(settings['grav']),rho0=np.asarray(settings['rho_0']),ck=np.asarray(settings['c_k']),ce=np.asarray(settings['c_eps']),mxl_min=np.asarray(settings['mxl_min']),mu_floor=np.asarray(settings['kappaM_min']),mu_max=np.asarray(settings['kappaM_max']),alpha_tke=np.asarray(settings['alpha_tke']));args=tuple(jnp.asarray(host[k]) for k in host);weights=np.asarray(L(settings['rho_0'])*L(profile['area_t'])*width.astype(L)*tr,dtype=float);report['inputs']=snapshot('aligned-physical-inputs',host);report['weights']=snapshot('work-weights',dict(weights=weights));report['actual_column']=selection['selected'];report['global_source_time_seconds']=alignment['time_alignment']['current_time_seconds'];before=dict(high=host['high'],low=host['low'],energy=host['energy'],previous_source=host['previous'],EKE=point['EKE'],elapsed_source=np.asarray(0.),elapsed_tracer=np.asarray(0.));report['initial']=snapshot('initial-local-carry',before);text=checked(SPEC['EOS_source']).read_text();check(hashlib.sha256(text.encode()).hexdigest()==historical['provenance']['source_sha256']['veros/core/density/gsw.py'],'sameindependentEOSsource');G=functions(text,types.SimpleNamespace(asarray=lambda x:x,sqrt=mp.sqrt,log=mp.log,maximum=max));F=functions(text,np)
 for key in list(F):
  if key=='rho0' or (key.startswith('v') and key[1:].isdigit()):F[key]=L(F[key])
 def evaluate(q):
  values=list(args);values[2]=args[2]*jnp.exp(q[:n]);values[3]=jnp.concatenate((args[3][:-1]*jnp.exp(q[n:]),jnp.zeros(1,dtype=q.dtype)));cn,z,event_args=prepare(*values);event=candidate_event(*event_args);out={key:event[key] for key in ('end','mean','mean_mu','mean_kh','heat')};out.update({key:z[key] for key in ('N','Nold','Nnew','M','Q','fraction','source0')});out.update(residual=jnp.concatenate((jnp.log(event['mean_mu']/values[2]),jnp.log(event['mean_kh'][:-1]/values[3][:-1]))),work=jnp.vdot(jnp.asarray(weights),z['N']*event['mean_kh']),cn_delta=cn['delta'],cn_high=cn['high'],cn_low=cn['low'],input_mu=values[2],input_kh=values[3],incoming_energy=values[9]);return out,event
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
   report.update(accepted=point_ref,accepted_event=event_ref,root_residual=err,tighter_work_change_J=float(abs(L(out['work'])-previous)),physical_roots=1);break
  previous=L(out['work']) if eligible else None;q=q-np.linalg.solve(J,out['residual'])
 else:raise AssertionError('Original16rootiteratecap')
 report['stage']='independent-full-law-trajectories';save();ODEs=[]
 for method in ('DOP853','RK45'):
  values,stats=full_law_ode(host,out,method,SPEC['budget']['maximum_rhs_per_ODE']);report['full_law_ODEs']+=1;comparisons=[]
  for key,true in values.items():
   difference=abs(out[key].astype(L)-true.astype(L));tolerance=L('1e-16')+L('1e-11')*abs(true.astype(L));comparisons.append(dict(moment=key,passed=bool(np.all(difference<=tolerance)),maximum_error=float(np.max(difference))));check(comparisons[-1]['passed'],'independentfull-law '+method+'/'+key)
  ODEs.append(dict(**stats,comparisons=comparisons,fields=snapshot('full-law-'+method,values)));report['independent_ODEs']=ODEs;save()
 report['stage']='independent-physical-audit';save();entry=dict(accepted=report['accepted'],accepted_event=report['accepted_event']);report['physical']=entry;carry=audit_candidate(entry,out,event,host,before,settings,profile,G,F,report,check,save,snapshot,arrays,SPEC['PE_recovery_bound_J'],'unclipped-first-step');count=int(event['segment_count']);Prtrace=event['segment_Pr'][:count,:-1];report.update(event_segments=count,visited_unclipped_Pr=bool(np.any((Prtrace>1)&(Prtrace<10))),causal_history=entry['endpoint']);check(report['root_iterates']<=16 and report['native_JVP_products']==7 and report['native_conditionals']<=22 and report['physical_roots']==1 and report['full_law_ODEs']==2 and report['MP_event_references']==1 and report['MP_event_exponentials']<=17 and report['MP_CN_solves']==4 and report['pressure_integrals']==8 and report['MP_work_density_evaluations']==12,'boundedoneunclippedphysicalroot');report.update(status='verified',stage='complete',unclipped_first_physical_step_verified=True,scope='Actual98E66Sfour-wet-levelcurrenttauprofilewithtime-alignedcapturedfrictionandfinitecurrentEKE. Prescribed900s43200scolumninterval,floored-viscosityhistorylaw,alloriginalphysical/independentwork/energycriteria. GeneratedowncausalCN/TKE/EKE/frictionhistoryfornextinterval. Initial7JVPsonlyrootpreconditioner;no verifiedphysicalcontrolresponseorcomparisonofhistorymodelsyet. No fullVeros/globaladoptionclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','unclipped_first_physical_step_verified','root_iterates','native_conditionals','root_residual','event_segments','visited_unclipped_Pr','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
