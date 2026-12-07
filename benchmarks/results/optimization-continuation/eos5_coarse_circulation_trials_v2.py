"""Carried implicit mixing response and native reverse through two half steps."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import json,hashlib,time as clock,traceback,sys,ast
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'eos5-coarse-circulation-trials-v2-specification.json';SPEC=json.loads(SP.read_text());sys.path.insert(0,SPEC['worktree']);sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps');p=Path(SPEC['configuration']['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==SPEC['configuration']['sha256'];fn=next(x for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='configure');exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),globals());configure('cpu')
import mpmath as mp
mp.mp.dps=80
import jax
import jax.numpy as jnp
from eos5_jax_pair_circulation_v1 import quantities,KEYS
from eos5_zero_start_bounds_v2 import startup_bounds
from eos5_physical_column_audit_v2 import audit_column
from eos5_column_reference_v2 import functions,exact
import zipfile,types
OUT=B/'eos5-coarse-circulation-trials-v2-cpu';OUT.mkdir(exist_ok=False);START=clock.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],halves=[],native_conditionals=0,physical_roots=0,MP_matrix_exponentials=0,MP_event_references=0,MP_event_exponentials=0,MP_CN_solves=0,pressure_integrals=0,MP_work_density_evaluations=0,new_AD=0,trials=[])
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
 coarse=load(SPEC['coarse']);response=load(SPEC['coarse_response']);check(coarse['native_zero_start_physical_step_verified'] and response['coarse_local_circulation_response_verified'],'validatedcoarsephysicalandresponse');base=arrays(coarse['inputs']);basepoint=arrays(coarse['primal']);solution=arrays(response['local_implicit_solution']);n=len(base['h']);weights=arrays(coarse['work_weights'])['weights'];q0=jnp.zeros(n-1,dtype=jnp.float64);names=tuple(base)
 csp=load(coarse['specification']);reference=load(csp['reference']);legacy=arrays(reference['accepted_root']);rs=load(reference['specification']);fund=load(rs['funding_result']);fs=load(fund['specification']);earlier=load(fs['increment_result']);es=load(load(load(earlier['specification'])['energy_result'])['specification']);historical=load(es['historical_parent']);floor=load(es['floor_result']);s=historical['response_settings'];profile=arrays(floor['selected_column']['profiles'])
 with zipfile.ZipFile(checked(floor['archived_sources'])) as z:text=z.read('veros/core/density/gsw.py').decode()
 check(hashlib.sha256(text.encode()).hexdigest()==historical['provenance']['source_sha256']['veros/core/density/gsw.py'],'archivedphysicalEOS');G=functions(text,types.SimpleNamespace(asarray=lambda x:x,sqrt=mp.sqrt,log=mp.log,maximum=max));F=functions(text,np)
 for k in list(F):
  if k=='rho0' or (k.startswith('v') and k[1:].isdigit()):F[k]=L(F[k])
 partial=load(SPEC['partial_result']);check(partial['physical_roots']==3 and partial['checks'][-1]['name']=='originalcombinedstartupbank 0.0003','specificsavedacceptancefailure');report['partial_result']=SPEC['partial_result'];report['prior_failed_checks']=[x for x in partial['checks'] if not x['passed']];report['trials']=partial['trials'][:2];report.update({k:partial[k] for k in ('native_conditionals','MP_matrix_exponentials','MP_event_references','MP_event_exponentials','MP_CN_solves','pressure_integrals','MP_work_density_evaluations')});report['physical_roots']=2;check(all(x['physical_trial_verified'] for x in report['trials']),'reusecompletedphysicaltrials')
 compiled=jax.jit(lambda q,a:quantities(1,q,a,jnp.asarray(weights)))
 for alpha in SPEC['signed_trials']:
  if any(x['alpha']==alpha for x in report['trials']):continue
  entry=dict(alpha=alpha,root_trials=[]);report['trials'].append(entry);report['stage']='physical-trial-'+str(alpha);host={k:v.copy() for k,v in base.items()};host['high'][2:]*=np.exp(alpha);host['low'][2:]*=np.exp(alpha);args=tuple(jnp.asarray(host[k]) for k in names);q=alpha*solution['qalpha'];previous_work=None;entry['inputs']=snapshot('trial-'+str(alpha)+'-inputs',host);save()
  first_request=1
  if alpha==.0003:
   failed=partial['trials'][2];last=arrays(failed['accepted']);check(all(np.array_equal(host[k],arrays(failed['inputs'])[k]) for k in host),'samefailedtrialinput');q=last['q']+last['residual'];previous_work=L(last['work']);first_request=failed['native_conditionals']+1;entry['resumed_from']=failed['accepted'];entry['previous_conditional_calls']=failed['native_conditionals']
  for request in range(first_request,17):
   out,event=compiled(jnp.asarray(q),args);jax.block_until_ready((out,event));out,event=host_tree(out),host_tree(event);out['incoming_energy']=host['energy'];report['native_conditionals']+=1;err=float(np.max(abs(out['residual'])));gap=abs(np.sum(weights.astype(L)*out['N'].astype(L)*out['input_kh'].astype(L))-L(out['work']));point=snapshot('trial-'+str(alpha)+'-request-'+str(request),dict(q=q,**out));entry['root_trials'].append(dict(request=request,root_residual=err,work_consistency_gap_J=float(gap),point=point));save();check(int(event['status'])==0 and bool(event['minimum_length_error_certified']),'nativezerostartadmission '+str(alpha)+'/'+str(request))
   dt=L(host['dt_mom']);flow=dt*(out['Q'].astype(L)@out['mean'].astype(L));source=dt*out['M'].astype(L)*out['mean_mu'].astype(L);debit=dt*host['eke_rate'].astype(L);work=L(host['dt_tracer'])*out['input_kh'].astype(L)*out['N'].astype(L);heat=dt*out['heat'].astype(L);bank=out['end'].astype(L)-host['energy'].astype(L)-flow-source-debit+work+heat;bank_bound=500*L(np.finfo(float).eps)*np.max(host['energy'].astype(L)+source+debit+np.maximum(flow,0));combined_bank=np.max(abs(bank))+np.max(event['bank_defect_bound'].astype(L));entry['root_trials'][-1].update(combined_native_bank_estimate=float(combined_bank),original_bank_bound=float(bank_bound));save()
   if err<=1e-13 and gap<=L('.01') and combined_bank<=bank_bound and previous_work is not None and abs(L(out['work'])-previous_work)<=L('.01'):
    entry.update(accepted=point,root_residual=err,tighter_work_change_J=float(abs(L(out['work'])-previous_work)),native_conditionals=request,accepted_event=snapshot('trial-'+str(alpha)+'-event',event));break
   previous_work=L(out['work']);q=q+out['residual']
  else:raise AssertionError('Original16conditionalrootcap')
  report['physical_roots']+=1;report['stage']='physical-audit-'+str(alpha);save();v=dict(N=out['N'],M=out['M'],Q=out['Q'],fraction=out['fraction'],bg=host['bg'],h=host['h'],EKE_debit=L(host['dt_mom'])*host['eke_rate'].astype(L));count=report['MP_matrix_exponentials'];proof=startup_bounds(v,s,profile,report,check);report['MP_matrix_exponentials']=count+1;entry['startup_proof']=snapshot('trial-'+str(alpha)+'-80digit-startup-proof',{k:np.asarray([str(x) for x in proof[k]]) for k in ('end_error','mean_error','kh_error','heat_error','bank_error','upper')});check(all(exact(event[a][j])>=proof[b][j] for a,b in (('upper_energy','upper'),('end_error','end_error'),('mean_error','mean_error'),('kh_error','kh_error'),('heat_error','heat_error'),('bank_defect_bound','bank_error')) for j in range(n)) and exact(event['work_error_bound_J'])>=proof['work_error'],'independentnativeerrorbounds '+str(alpha));trace=dict(segment_count=np.asarray(1),segment_dt=np.asarray([host['dt_mom']]),segment_event_threshold=np.zeros((1,n)),energy_path=np.stack((host['energy'],out['end'])));before=dict(zip(('T','S','U','V'),host['high'].astype(L)+host['low'].astype(L)));before.update(high=host['high'],low=host['low'],energy=host['energy'],EKE=legacy['EKE_initial'],previous_source=host['previous'],elapsed_source=np.asarray(0.),elapsed_tracer=np.asarray(0.));audit_column(entry,out,trace,host,before,s,profile,G,F,report,check,save,snapshot,arrays,SPEC['PE_recovery_bound_J'],'circulation-'+str(alpha));check(exact(entry['local_bank_error'])+max(proof['bank_error'])<=exact(entry['local_bank_bound']),'originalcombinedstartupbank '+str(alpha));entry['physical_trial_verified']=True;save()
 report['stage']='finite-physical-prediction';D=L(response['solved_work_tangent_J']);basework=L(basepoint['work']);byalpha={x['alpha']:x for x in report['trials']};central=[];taylor=[];predictions=[]
 for radius in (.001,.0003):
  plus,minus=byalpha[radius],byalpha[-radius];fd=(L(plus['mixing_work_J'])-L(minus['mixing_work_J']))/(2*L(radius));err=abs(fd-D);bound=L('1e-8')+L('.002')*max(abs(fd),abs(D));central.append(dict(radius=radius,physical_central_difference_J=float(fd),derivative_error_J=float(err),original_bound_J=float(bound),passed=bool(err<=bound)));check(err<=bound,'originalsignedphysicalFD '+str(radius))
 for sign in (1,-1):
  remainders=[]
  for radius in (.001,.0003):
   alpha=sign*radius;entry=byalpha[alpha];actual=L(entry['mixing_work_J'])-basework;predicted=L(alpha)*D;remainder=abs(actual-predicted);relative=remainder/abs(actual);predictions.append(dict(alpha=alpha,actual_change_J=float(actual),predicted_change_J=float(predicted),error_J=float(remainder),relative_error=float(relative),passed=bool(relative<=L('.1'))));check(relative<=L('.1'),'originalusefulfiniteprediction '+str(alpha));remainders.append(remainder)
  order=float(np.log(remainders[0]/remainders[1])/np.log(L('.001')/L('.0003')));resolved=min(remainders)>L('.04');taylor.append(dict(sign=sign,order=order,resolved=bool(resolved),remainders_J=list(map(float,remainders)),passed=bool(resolved and order>=1.8)));check(resolved and order>=1.8,'originalresolvedTaylor '+str(sign))
 report.update(central_differences=central,Taylor_orders=taylor,finite_predictions=predictions);check(report['native_conditionals']<=64 and report['physical_roots']==4 and report['MP_matrix_exponentials']==5 and report['MP_event_references']==5 and report['MP_CN_solves']==20 and report['pressure_integrals']==140 and report['MP_work_density_evaluations']==260,'boundedcoarsephysicaltrials');report.update(status='verified',stage='complete',coarse_physical_circulation_prediction_verified=True,scope='Actualfresh98E/2Scolumn,originalsigned.001/.0003loginitialU/Vcontrol,zeroinitialTKE/history,finiteunchangedEKE,1800s86400sclocks. Independentlyauditedphysicalroots,originalFD/Taylor/usefulfinitepredictionverified. Finepairwithactualhistoryandmatchedtimeresponsephysicaltrialsremain;originalnativehistorypolicyfailureunchanged.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','coarse_physical_circulation_prediction_verified','native_conditionals','physical_roots','central_differences','Taylor_orders','finite_predictions','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
