"""Matched-time native fresh-column startup and generated source history."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import json,hashlib,time,traceback,sys,types,zipfile
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'eos5-fresh-history-v3-specification.json';SPEC=json.loads(SP.read_text());sys.path.insert(0,SPEC['worktree']);sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
import mpmath as mp
import ast
configuration=SPEC['runtime_configuration'];configuration_path=Path(configuration['path']);assert hashlib.sha256(configuration_path.read_bytes()).hexdigest()==configuration['sha256'];configuration_function=next(n for n in ast.parse(configuration_path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='configure');exec(compile(ast.Module(body=[configuration_function],type_ignores=[]),str(configuration_path),'exec'),globals());configure('cpu')
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.prepared_column_native import prepare
from benchmarks.ad_demos.prepared_column_startup import integrate_empty
from benchmarks.ad_demos.prepared_column_events import integrate
from eos5_zero_start_bounds_v2 import startup_bounds
from eos5_physical_column_audit_v2 import audit_column
from eos5_column_reference_v2 import functions,exact
OUT=B/'eos5-fresh-history-v3-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],halves=[],native_conditionals=0,physical_roots=0,MP_matrix_exponentials=0,MP_event_references=0,MP_event_exponentials=0,MP_CN_solves=0,pressure_integrals=0,MP_work_density_evaluations=0,new_AD=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def snapshot(name,values):p=OUT/(name+'.npz');np.savez_compressed(p,**values);return ref(p)
def host_tree(values):return {k:np.asarray(v).copy() for k,v in values.items()}
class ScientificStop(Exception):pass
try:
 checked(SPEC['producer'])
 for v in SPEC['sources']:checked(v)
 coarse=load(SPEC['coarse']);check(coarse['native_zero_start_physical_step_verified'],'verifiedcoarsezerostart');host0=arrays(coarse['inputs']);n=len(host0['h']);csp=load(coarse['specification']);reference=load(csp['reference']);legacy=arrays(reference['accepted_root']);sp=load(reference['specification']);fund=load(sp['funding_result']);fs=load(fund['specification']);earlier=load(fs['increment_result']);es=load(load(load(earlier['specification'])['energy_result'])['specification']);historical=load(es['historical_parent']);floor=load(es['floor_result']);s0=historical['response_settings'];profile=arrays(floor['selected_column']['profiles']);rho=L(host0['rho0']);area=L(profile['area_t']);dt=900.;tracer=43200.;weights=np.asarray(rho*area*host0['width'].astype(L)*L(tracer),dtype=float);before=dict(zip(('T','S','U','V'),host0['high']));before.update(high=host0['high'],low=host0['low'],energy=host0['energy'],previous_source=host0['previous'],EKE=legacy['EKE_initial'],elapsed_source=np.asarray(0.),elapsed_tracer=np.asarray(0.));mu_guess=host0['mu'].copy();kh_guess=host0['kh'].copy();mp.mp.dps=80
 with zipfile.ZipFile(checked(floor['archived_sources'])) as z:text=z.read('veros/core/density/gsw.py').decode()
 check(hashlib.sha256(text.encode()).hexdigest()==historical['provenance']['source_sha256']['veros/core/density/gsw.py'],'independentarchivedEOS');G=functions(text,types.SimpleNamespace(asarray=lambda x:x,sqrt=mp.sqrt,log=mp.log,maximum=max));F=functions(text,np)
 for k in list(F):
  if k=='rho0' or (k.startswith('v') and k[1:].isdigit()):F[k]=L(F[k])
 def column(mode,q,args,weights):
  values=list(args);values[2]=args[2]*jnp.exp(q[:n]);values[3]=jnp.concatenate((args[3][:-1]*jnp.exp(q[n:]),jnp.zeros(1,dtype=q.dtype)));cn,z,event_args=prepare(*values)
  if mode==1:
   event=integrate_empty(*event_args,weights);trace=dict(segment_count=jnp.asarray(1),segment_dt=jnp.asarray([dt]),segment_event_threshold=jnp.zeros((1,n),dtype=q.dtype),segment_Pr=jnp.full((1,n),10.,dtype=q.dtype),energy_path=jnp.stack((values[9],event['end'])),times=jnp.asarray([0.,dt]),status=event['status'],continuous_branch_certified=event['minimum_length_error_certified'],stage_minimum=jnp.asarray(0.))
  else:
   event=integrate(*event_args);trace={k:event[k] for k in ('segment_count','segment_dt','segment_event_threshold','segment_Pr','energy_path','times','status','continuous_branch_certified','stage_minimum')}
  out={k:event[k] for k in ('end','mean','mean_mu','mean_kh','heat')};out.update({k:z[k] for k in ('N','Nold','Nnew','M','Q','fraction','source0')});out.update(cn_delta=cn['delta'],cn_high=cn['high'],cn_low=cn['low'],input_mu=values[2],input_kh=values[3],incoming_energy=values[9],work=jnp.vdot(weights,z['N']*event['mean_kh']));res=jnp.concatenate((jnp.log(event['mean_mu']/values[2]),jnp.log(event['mean_kh'][:-1]/values[3][:-1])));out['residual']=res;return out,event,trace
 partial=load(SPEC['partial_result']);check(partial['native_conditionals']==4 and partial['physical_roots']==1,'savedacceptedfirsthalf');report['native_conditionals']=partial['native_conditionals'];report['MP_matrix_exponentials']=partial['MP_matrix_exponentials'];report['partial_result']=SPEC['partial_result'];report['prior_failed_checks']=[x for x in partial['checks'] if not x['passed']]
 compiled=jax.jit(column,static_argnums=0)
 for phase in (1,2):
  report['stage']='half-'+str(phase)+'-mean-solve';debit=L(dt)*host0['eke_rate'].astype(L);check(np.all(debit<=before['EKE']),'finiteunchangedpoweravailable '+str(phase));host=dict(host0,high=before['high'],low=before['low'],mu=mu_guess,kh=kh_guess,energy=np.asarray(before['energy'],dtype=float),previous=np.asarray(before['previous_source'],dtype=float),eke_rate=host0['eke_rate'],dt_mom=np.asarray(dt),dt_tracer=np.asarray(tracer));args=tuple(jnp.asarray(host[k]) for k in host);s=dict(s0,dt_mom=dt,dt_tracer=tracer);entry=dict(phase=phase,mode='empty-start' if phase==1 else 'positive-energy/generated-history',initial=snapshot('half-'+str(phase)+'-initial',before),inputs=snapshot('half-'+str(phase)+'-inputs',host),trials=[]);report['halves'].append(entry);q=np.zeros(2*n-1);previous_eligible=None
  if phase==1:
   import copy
   old_entry=copy.deepcopy(partial['halves'][0]);old_inputs=arrays(old_entry['inputs']);check(all(np.array_equal(host[k],old_inputs[k]) for k in host),'samefirsthalfinput');old_point=arrays(old_entry['accepted']);q=old_point['q'];out,event,trace=compiled(phase,jnp.asarray(q),args,jnp.asarray(weights));jax.block_until_ready((out,event,trace));out,event,trace=host_tree(out),host_tree(event),host_tree(trace);report['native_conditionals']+=1;check(all(np.array_equal(out[k],old_point[k]) for k in out),'bitwisephysicalstatepreservedbycertificatefix');check(int(trace['status'])==0 and bool(trace['continuous_branch_certified']),'repairedfirsthalfcertificateadmitted');entry=old_entry;report['halves'][-1]=entry;entry['original_accepted_event']=entry['accepted_event'];entry['accepted_event']=snapshot('half-1-repaired-certificate',event);entry['certificate_revalidation']=dict(physical_state_bitwise_unchanged=True,call_count=1,point=snapshot('half-1-revalidated-point',dict(q=q,**out)));save()
  else:
   for request in range(1,17):
    check(report['native_conditionals']<32,'totalconditionalcallcap');out,event,trace=compiled(phase,jnp.asarray(q),args,jnp.asarray(weights));jax.block_until_ready((out,event,trace));out,event,trace=host_tree(out),host_tree(event),host_tree(trace);report['native_conditionals']+=1;err=float(np.max(abs(out['residual'])));CNwork=np.sum(weights.astype(L)*out['input_kh'].astype(L)*out['N'].astype(L));gap=abs(L(out['work'])-CNwork);trial=dict(request=request,root_residual=err,work_consistency_gap_J=float(gap),native_status=int(trace['status']),point=snapshot('half-'+str(phase)+'-request-'+str(request),dict(q=q.copy(),**out)),event=snapshot('half-'+str(phase)+'-event-'+str(request),event),trace=snapshot('half-'+str(phase)+'-trace-'+str(request),trace));entry['trials'].append(trial);save()
    if int(trace['status'])!=0 or not bool(trace['continuous_branch_certified']):
     report.update(status='verified',native_history_admission_passed=False,scientific_miss='Native admission rejected half '+str(phase),failed_half=phase,failed_request=request);raise ScientificStop()
    eligible=err<=1e-13 and gap<=L('.01')
    if eligible and previous_eligible is not None:
     change=abs(L(out['work'])-L(previous_eligible['work']))
     if change<=L('.01'):entry.update(accepted=trial['point'],accepted_trace=trial['trace'],accepted_event=trial['event'],root_residual=err,tighter_work_change_J=float(change),native_conditionals=request);break
    previous_eligible=dict(work=out['work'].copy()) if eligible else None;q=q+out['residual']
   else:
    report.update(status='verified',native_history_admission_passed=True,matched_time_physical_screen_passed=False,scientific_miss='Original mean iteration cap exhausted at half '+str(phase));raise ScientificStop()
  report['physical_roots']+=1;report['stage']='half-'+str(phase)+'-independent-physical-audit';save();proof=None
  if phase==1:
   old_proof=arrays(entry['independent_startup_bound']);proof={k:mp.matrix([mp.mpf(str(x)) for x in old_proof[k]]) for k in old_proof};proof['work_error']=sum(exact(rho)*exact(area)*exact(host['width'][j])*exact(tracer)*exact(out['N'][j])*proof['kh_error'][j] for j in range(n));entry['reused_independent_startup_bound']=True;check(all(exact(event[a][j])>=proof[b][j] for a,b in (('upper_energy','upper'),('end_error','end_error'),('mean_error','mean_error'),('kh_error','kh_error'),('heat_error','heat_error'),('bank_defect_bound','bank_error')) for j in range(n)) and exact(event['work_error_bound_J'])>=proof['work_error'],'nativehalfstartupboundsconservative')
  count=int(trace['segment_count']);check(report['MP_matrix_exponentials']+report['MP_event_exponentials']+count<=59,'independenteventsegmentcap');before=audit_column(entry,out,trace,host,before,s,profile,G,F,report,check,save,snapshot,arrays,SPEC['PE_recovery_bound_J'],'fresh-half-'+str(phase))
  if proof is not None:
   combined=exact(entry['local_bank_error'])+max(proof['bank_error']);entry['combined_minimumlength_bank_bound']=float(combined);check(combined<=exact(entry['local_bank_bound']),'originalhalfbankincludingstartupdefect')
  mu_guess=out['input_mu'].copy();kh_guess=out['input_kh'].copy();save()
 check(float(before['elapsed_source'])==1800. and float(before['elapsed_tracer'])==86400.,'samephysicalhorizon');keys=list(SPEC['allocation_budgets_J']);fine={k:sum(h[k] for h in report['halves']) for k in keys if k!='physical_TKE_final_J'};fine['physical_TKE_final_J']=report['halves'][-1]['physical_TKE_final_J'];comparisons=[];allowance=3*SPEC['PE_recovery_bound_J']
 for k in keys:
  diff=fine[k]-coarse['physical'][k];budget=SPEC['allocation_budgets_J'][k];passed=abs(diff)+allowance<=budget;resolved_miss=abs(diff)-allowance>budget;check(passed or resolved_miss,'resolvedtimeallocationdecision '+k);comparisons.append(dict(observation=k,coarse_J=coarse['physical'][k],fine_J=fine[k],difference_J=diff,allowance_J=allowance,budget_J=budget,passed=bool(passed)))
 report.update(status='verified',stage='complete',native_history_admission_passed=True,matched_time_physical_screen_passed=all(x['passed'] for x in comparisons),time_allocations=comparisons);save();check(report['native_conditionals']<=32 and report['physical_roots']==2 and report['MP_matrix_exponentials']==1 and report['MP_CN_solves']==8 and report['pressure_integrals']==56 and report['MP_work_density_evaluations']==104,'boundedmatchedtimephysicalwork')
except ScientificStop:report['stage']='scientific-stop'
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP),scope='Sameactualfreshzerocolumn/matched1800s86400shorizon,two900s43200shalves,physicalcarry/EKE/generatedsourcehistoryadvanced. Nativeuncertifiedadmissionisnotaphysicalnegativeenergyclaim. No automaticrefinement/historyfreeze/seed/supply/tolerance/capchange. Successfulpairedscreenisnotcontinuumbound/globaladoption.');save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_history_admission_passed','matched_time_physical_screen_passed','scientific_miss','failed_half','failed_request','native_conditionals','physical_roots','time_allocations','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
