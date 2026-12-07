"""Carried implicit mixing response and native reverse through two half steps."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import json,hashlib,time as clock,traceback,sys,ast
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'eos5-fine-circulation-trials-v1-specification.json';SPEC=json.loads(SP.read_text());sys.path.insert(0,SPEC['worktree']);sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps');p=Path(SPEC['configuration']['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==SPEC['configuration']['sha256'];fn=next(x for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='configure');exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),globals());configure('cpu')
import mpmath as mp
mp.mp.dps=80
import jax
import jax.numpy as jnp
from eos5_jax_pair_circulation_v1 import quantities,KEYS
from eos5_zero_start_bounds_v2 import startup_bounds
from eos5_physical_column_audit_v2 import audit_column
from eos5_column_reference_v2 import functions,exact
import zipfile,types
from eos5_floor_history_reference_v1 import reference_mapping as floor_reference
audit_floor_column=types.FunctionType(audit_column.__code__,dict(audit_column.__globals__,reference_mapping=floor_reference))
OUT=B/'eos5-fine-circulation-trials-v1-cpu';OUT.mkdir(exist_ok=False);START=clock.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],halves=[],native_conditionals=0,physical_roots=0,MP_matrix_exponentials=0,MP_event_references=0,MP_event_exponentials=0,MP_CN_solves=0,pressure_integrals=0,MP_work_density_evaluations=0,new_AD=0,trials=[])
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
 coarse=load(SPEC['coarse']);response=load(SPEC['pair_response']);coarse_trials=load(SPEC['coarse_trials']);check(response['pair_circulation_forward_reverse_verified'] and coarse_trials['coarse_physical_circulation_prediction_verified'],'physicalandcompleteADprerequisites');base=arrays(coarse['inputs']);n=len(base['h']);weights=arrays(coarse['work_weights'])['weights']/2;names=tuple(base);saved_hosts=[arrays(x['inputs']) for x in response['halves']];solutions=[arrays(x['implicit_solution']) for x in response['halves']];baseline=sum(L(arrays(x['primal'])['work']) for x in response['halves'])
 csp=load(coarse['specification']);reference=load(csp['reference']);legacy=arrays(reference['accepted_root']);rs=load(reference['specification']);fund=load(rs['funding_result']);fs=load(fund['specification']);earlier=load(fs['increment_result']);es=load(load(load(earlier['specification'])['energy_result'])['specification']);historical=load(es['historical_parent']);floor=load(es['floor_result']);s=historical['response_settings'];profile=arrays(floor['selected_column']['profiles'])
 with zipfile.ZipFile(checked(floor['archived_sources'])) as z:text=z.read('veros/core/density/gsw.py').decode()
 check(hashlib.sha256(text.encode()).hexdigest()==historical['provenance']['source_sha256']['veros/core/density/gsw.py'],'archivedphysicalEOS');G=functions(text,types.SimpleNamespace(asarray=lambda x:x,sqrt=mp.sqrt,log=mp.log,maximum=max));F=functions(text,np)
 for k in list(F):
  if k=='rho0' or (k.startswith('v') and k[1:].isdigit()):F[k]=L(F[k])
 compiled=[jax.jit(lambda q,a,mode=mode:quantities(mode,q,a,jnp.asarray(weights))) for mode in (1,2)];s=dict(s,dt_mom=900.,dt_tracer=43200.,column_minimum_layer_thickness=float(min(base['h'])));coarse_by={x['alpha']:x for x in coarse_trials['trials']};keys=('mixing_work_J','dissipation_J','friction_credit_J','finite_enthalpy_change_J','nonlinear_pressure_conversion_J','physical_TKE_final_J')
 for alpha in SPEC['signed_trials']:
  trial=dict(alpha=alpha,halves=[]);report['trials'].append(trial);initial_high=base['high'].copy();initial_low=base['low'].copy();initial_high[2:]*=np.exp(alpha);initial_low[2:]*=np.exp(alpha);before=dict(high=initial_high,low=initial_low,energy=base['energy'],previous_source=base['previous'],EKE=legacy['EKE_initial'],elapsed_source=np.asarray(0.),elapsed_tracer=np.asarray(0.))
  for mode in (1,2):
   label=str(alpha)+'-half-'+str(mode);entry=dict(mode=mode,root_trials=[]);trial['halves'].append(entry);report['stage']='physical-trial-'+label;host={k:v.copy() for k,v in saved_hosts[mode-1].items()};host.update(high=before['high'],low=before['low'],energy=before['energy'],previous=before['previous_source']);args=tuple(jnp.asarray(host[k]) for k in names);q=alpha*solutions[mode-1]['qalpha'];previous_work=None;entry['inputs']=snapshot('trial-'+label+'-inputs',host);save()
   for request in range(1,17):
    out,event=compiled[mode-1](jnp.asarray(q),args);jax.block_until_ready((out,event));out,event=host_tree(out),host_tree(event);out['incoming_energy']=host['energy'];report['native_conditionals']+=1;err=float(np.max(abs(out['residual'])));gap=abs(np.sum(weights.astype(L)*out['N'].astype(L)*out['input_kh'].astype(L))-L(out['work']));point=snapshot('trial-'+label+'-request-'+str(request),dict(q=q,**out));entry['root_trials'].append(dict(request=request,root_residual=err,work_consistency_gap_J=float(gap),point=point));save();check(int(event['status'])==0 and (bool(event['minimum_length_error_certified']) if mode==1 else bool(event['floor_domain_certified'])),'nativeadmission '+label+'/'+str(request))
    dt=L(host['dt_mom']);flow=dt*(out['Q'].astype(L)@out['mean'].astype(L));source=dt*out['M'].astype(L)*out['mean_mu'].astype(L);debit=dt*host['eke_rate'].astype(L);work=L(host['dt_tracer'])*out['input_kh'].astype(L)*out['N'].astype(L);heat=dt*out['heat'].astype(L);bank=out['end'].astype(L)-host['energy'].astype(L)-flow-source-debit+work+heat;bank_bound=500*L(np.finfo(float).eps)*np.max(host['energy'].astype(L)+source+debit+np.maximum(flow,0));combined_bank=np.max(abs(bank))+(np.max(event['bank_defect_bound'].astype(L)) if mode==1 else L(0));entry['root_trials'][-1].update(combined_native_bank_estimate=float(combined_bank),original_bank_bound=float(bank_bound));save()
    if err<=1e-13 and gap<=L('.01') and combined_bank<=bank_bound and previous_work is not None and abs(L(out['work'])-previous_work)<=L('.01'):
     entry.update(accepted=point,root_residual=err,tighter_work_change_J=float(abs(L(out['work'])-previous_work)),native_conditionals=request,accepted_event=snapshot('trial-'+label+'-event',event));break
    previous_work=L(out['work']);q=q+out['residual']
   else:raise AssertionError('Original16conditionalrootcap')
   report['physical_roots']+=1;report['stage']='physical-audit-'+label;save();proof=None
   if mode==1:
    v=dict(N=out['N'],M=out['M'],Q=out['Q'],fraction=out['fraction'],bg=host['bg'],h=host['h'],EKE_debit=L(host['dt_mom'])*host['eke_rate'].astype(L));count=report['MP_matrix_exponentials'];proof=startup_bounds(v,s,profile,report,check);report['MP_matrix_exponentials']=count+1;entry['startup_proof']=snapshot('trial-'+label+'-80digit-startup-proof',{k:np.asarray([str(x) for x in proof[k]]) for k in ('end_error','mean_error','kh_error','heat_error','bank_error','upper')});check(all(exact(event[a][j])>=proof[b][j] for a,b in (('upper_energy','upper'),('end_error','end_error'),('mean_error','mean_error'),('kh_error','kh_error'),('heat_error','heat_error'),('bank_defect_bound','bank_error')) for j in range(n)) and exact(event['work_error_bound_J'])>=proof['work_error'],'independentnativeerrorbounds '+label)
   trace=dict(segment_count=np.asarray(1),segment_dt=np.asarray([host['dt_mom']]),segment_event_threshold=np.zeros((1,n)),energy_path=np.stack((host['energy'],out['end'])));before=(audit_column if mode==1 else audit_floor_column)(entry,out,trace,host,before,s,profile,G,F,report,check,save,snapshot,arrays,SPEC['PE_recovery_bound_J'],'circulation-'+label)
   if mode==1:check(exact(entry['local_bank_error'])+max(proof['bank_error'])<=exact(entry['local_bank_bound']),'originalcombinedstartupbank '+label)
   entry['physical_trial_verified']=True;save()
  trial.update({k:trial['halves'][-1][k] if k=='physical_TKE_final_J' else sum(x[k] for x in trial['halves']) for k in keys});trial['time_allocations']=[]
  for k in keys:
   diff=L(trial[k])-L(coarse_by[alpha][k]);budget=L('.01')*abs(L(coarse_by[alpha][k]));allowance=3*L(SPEC['PE_recovery_bound_J']);passed=abs(diff)+allowance<=budget;trial['time_allocations'].append(dict(observation=k,difference_J=float(diff),budget_J=float(budget),allowance_J=float(allowance),passed=bool(passed)));check(passed,'originalpairedphysicaltimeallocation '+str(alpha)+'/'+k)
  actual=L(trial['mixing_work_J'])-baseline;coarse_actual=L(coarse_by[alpha]['mixing_work_J'])-L(arrays(coarse['primal'])['work']);difference=actual-coarse_actual;allowance=L('.04');budget=L('.01')*abs(coarse_actual);trial['mixing_response_time_screen']=dict(fine_change_J=float(actual),coarse_change_J=float(coarse_actual),difference_J=float(difference),allowance_J=float(allowance),budget_J=float(budget),passed=bool(abs(difference)+allowance<=budget));check(abs(difference)+allowance<=budget,'onepercentphysicalmixingresponseatmatchedtime '+str(alpha));save()
 report['stage']='finite-physical-prediction';D=L(response['solved_cumulative_work_tangent_J']);byalpha={x['alpha']:x for x in report['trials']};central=[];taylor=[];predictions=[]
 for radius in (.001,.0003):
  plus,minus=byalpha[radius],byalpha[-radius];fd=(L(plus['mixing_work_J'])-L(minus['mixing_work_J']))/(2*L(radius));err=abs(fd-D);bound=L('1e-8')+L('.002')*max(abs(fd),abs(D));central.append(dict(radius=radius,physical_central_difference_J=float(fd),derivative_error_J=float(err),original_bound_J=float(bound),passed=bool(err<=bound)));check(err<=bound,'originalsignedphysicalFD '+str(radius))
 for sign in (1,-1):
  remainders=[]
  for radius in (.001,.0003):
   alpha=sign*radius;entry=byalpha[alpha];actual=L(entry['mixing_work_J'])-baseline;predicted=L(alpha)*D;remainder=abs(actual-predicted);relative=remainder/abs(actual);predictions.append(dict(alpha=alpha,actual_change_J=float(actual),predicted_change_J=float(predicted),error_J=float(remainder),relative_error=float(relative),passed=bool(relative<=L('.1'))));check(relative<=L('.1'),'originalusefulfiniteprediction '+str(alpha));remainders.append(remainder)
  order=float(np.log(remainders[0]/remainders[1])/np.log(L('.001')/L('.0003')));resolved=min(remainders)>L('.04');taylor.append(dict(sign=sign,order=order,resolved=bool(resolved),remainders_J=list(map(float,remainders)),passed=bool(resolved and order>=1.8)));check(resolved and order>=1.8,'originalresolvedTaylor '+str(sign))
 report.update(central_differences=central,Taylor_orders=taylor,finite_predictions=predictions);check(report['native_conditionals']<=128 and report['physical_roots']==8 and report['MP_matrix_exponentials']==4 and report['MP_event_references']==8 and report['MP_CN_solves']==32 and report['pressure_integrals']==224 and report['MP_work_density_evaluations']==416,'boundedfinephysicaltrials');report.update(status='verified',stage='complete',fine_physical_circulation_prediction_verified=True,physical_mixing_response_time_screen_passed=True,scope='Actualfresh98E/2Scolumn,originalsigned.001/.0003loginitialU/Vcontrol,zeroinitialTKE/history,finiteunchangedEKE,two900s43200shalveswithallphysicalcarry/generatedhistory. Explicitfloor-historycandidateonly. Independentlyauditedphysicalroots,originalFD/Taylor/usefulfinitepredictionand1%physicalmixingresponsematchedtimescreenverified. Defaultnativepolicyfailureunchanged;nofullVerosstep/global/longertrajectoryclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','fine_physical_circulation_prediction_verified','physical_mixing_response_time_screen_passed','native_conditionals','physical_roots','Taylor_orders','finite_predictions','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
