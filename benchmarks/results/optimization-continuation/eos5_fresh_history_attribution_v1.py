"""One diagnostic root changing only the lagged constitutive history input."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import json,hashlib,time,traceback,sys,types,zipfile,ast
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'eos5-fresh-history-attribution-v1-specification.json';SPEC=json.loads(SP.read_text());sys.path.insert(0,SPEC['worktree']);sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps');configuration=SPEC['runtime_configuration'];configuration_path=Path(configuration['path']);assert hashlib.sha256(configuration_path.read_bytes()).hexdigest()==configuration['sha256'];configuration_function=next(n for n in ast.parse(configuration_path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='configure');exec(compile(ast.Module(body=[configuration_function],type_ignores=[]),str(configuration_path),'exec'),globals());configure('cpu')
import mpmath as mp
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.prepared_column_native import prepare
from benchmarks.ad_demos.prepared_column_events import integrate
from eos5_physical_column_audit_v2 import audit_column
from eos5_column_reference_v2 import functions
OUT=B/'eos5-fresh-history-attribution-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],trials=[],native_conditionals=0,new_roots=0,MP_event_references=0,MP_event_exponentials=0,MP_CN_solves=0,pressure_integrals=0,MP_work_density_evaluations=0,new_AD=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def snapshot(name,values):p=OUT/(name+'.npz');np.savez_compressed(p,**values);return ref(p)
def host_tree(values):return {k:np.asarray(v).copy() for k,v in values.items()}
try:
 checked(SPEC['producer'])
 for v in SPEC['sources']:checked(v)
 native=load(SPEC['native_history']);ns=load(native['specification']);coarse=load(ns['coarse']);check(native['native_history_admission_passed'] and not native['matched_time_physical_screen_passed'],'retainednativepairedtimefailure');half=native['halves'][1];before=arrays(half['initial']);original=arrays(half['inputs']);accepted=arrays(half['accepted']);host=dict(original,mu=accepted['input_mu'],kh=accepted['input_kh'],previous=np.zeros_like(original['previous']));check(all(np.array_equal(host[k],original[k]) for k in host if k not in ('mu','kh','previous')),'onlyconstitutivehistorychangedatfixedincomingstate');report['native_incoming']=half['initial'];report['diagnostic_inputs']=snapshot('counterfactual-inputs',host);report['history_change']=dict(original=snapshot('native-lagged-history',dict(previous=original['previous'])),counterfactual='Exactlyzero,thecoarseinitialhistory. Thisisadiagnosticconstitutiveinput,notanewnativeinitializationoradoptedtimepolicy.');csp=load(coarse['specification']);reference=load(csp['reference']);sp=load(reference['specification']);fund=load(sp['funding_result']);fs=load(fund['specification']);earlier=load(fs['increment_result']);es=load(load(load(earlier['specification'])['energy_result'])['specification']);historical=load(es['historical_parent']);floor=load(es['floor_result']);s=dict(historical['response_settings'],dt_mom=float(host['dt_mom']),dt_tracer=float(host['dt_tracer']));profile=arrays(floor['selected_column']['profiles']);n=len(host['h']);rho=L(host['rho0']);area=L(profile['area_t']);weights=np.asarray(rho*area*host['width'].astype(L)*L(host['dt_tracer']),dtype=float);args=tuple(jnp.asarray(host[k]) for k in host);q=np.zeros(2*n-1);previous=None;mp.mp.dps=80
 def column(q):
  values=list(args);values[2]=args[2]*jnp.exp(q[:n]);values[3]=jnp.concatenate((args[3][:-1]*jnp.exp(q[n:]),jnp.zeros(1,dtype=q.dtype)));cn,z,event_args=prepare(*values);event=integrate(*event_args);out={k:event[k] for k in ('end','mean','mean_mu','mean_kh','heat')};out.update({k:z[k] for k in ('N','Nold','Nnew','M','Q','fraction','source0')});out.update(cn_delta=cn['delta'],cn_high=cn['high'],cn_low=cn['low'],input_mu=values[2],input_kh=values[3],incoming_energy=values[9],work=jnp.vdot(jnp.asarray(weights),z['N']*event['mean_kh']),residual=jnp.concatenate((jnp.log(event['mean_mu']/values[2]),jnp.log(event['mean_kh'][:-1]/values[3][:-1]))));trace={k:event[k] for k in ('segment_count','segment_dt','segment_event_threshold','segment_Pr','energy_path','times','status','continuous_branch_certified','stage_minimum')};return out,trace
 compiled=jax.jit(column);report['stage']='diagnostic-history-root';save()
 for request in range(1,17):
  out,trace=compiled(jnp.asarray(q));jax.block_until_ready((out,trace));out,trace=host_tree(out),host_tree(trace);report['native_conditionals']+=1;err=float(np.max(abs(out['residual'])));CNwork=np.sum(weights.astype(L)*out['input_kh'].astype(L)*out['N'].astype(L));gap=abs(L(out['work'])-CNwork);trial=dict(request=request,root_residual=err,work_gap_J=float(gap),point=snapshot('request-'+str(request),dict(q=q,**out)),trace=snapshot('trace-'+str(request),trace));report['trials'].append(trial);save();check(int(trace['status'])==0 and bool(trace['continuous_branch_certified']),'diagnosticnativeeventadmission '+str(request));eligible=err<=1e-13 and gap<=L('.01')
  if eligible and previous is not None and abs(L(out['work'])-previous)<=L('.01'):report.update(accepted=trial['point'],accepted_trace=trial['trace'],root_residual=err,tighter_work_change_J=float(abs(L(out['work'])-previous)));break
  previous=L(out['work']) if eligible else None;q=q+out['residual']
 else:raise AssertionError('diagnostic root16call cap')
 report['new_roots']=1;report['stage']='independent-counterfactual-physical-audit';save()
 with zipfile.ZipFile(checked(floor['archived_sources'])) as z:text=z.read('veros/core/density/gsw.py').decode()
 check(hashlib.sha256(text.encode()).hexdigest()==historical['provenance']['source_sha256']['veros/core/density/gsw.py'],'archivedphysicalEOS');G=functions(text,types.SimpleNamespace(asarray=lambda x:x,sqrt=mp.sqrt,log=mp.log,maximum=max));F=functions(text,np)
 for k in list(F):
  if k=='rho0' or (k.startswith('v') and k[1:].isdigit()):F[k]=L(F[k])
 entry=dict(accepted=report['accepted'],accepted_trace=report['accepted_trace']);report['physical']=entry;check(int(trace['segment_count'])<=57,'diagnosticeventreferencecap');audit_column(entry,out,trace,host,before,s,profile,G,F,report,check,save,snapshot,arrays,SPEC['PE_recovery_bound_J'],'history-counterfactual');native_alloc={x['observation']:x for x in native['time_allocations']};comparisons=[];allowance=3*SPEC['PE_recovery_bound_J']
 for key,budget in SPEC['allocation_budgets_J'].items():
  cf=entry[key] if key=='physical_TKE_final_J' else native['halves'][0][key]+entry[key];coarse_value=coarse['physical'][key];cf_error=cf-coarse_value;native_error=native_alloc[key]['difference_J'];native_value=native_alloc[key]['fine_J'];resolved=abs(native_error)>allowance;share=(native_error-cf_error)/native_error if resolved else None;comparisons.append(dict(observation=key,coarse_J=coarse_value,native_fine_J=native_value,counterfactual_fine_J=cf,native_error_J=native_error,counterfactual_error_J=cf_error,history_contribution_J=native_value-cf,share_of_resolved_native_discrepancy=share,budget_J=budget,allowance_J=allowance,counterfactual_within_same_screen=bool(abs(cf_error)+allowance<=budget)))
 report['attribution']=comparisons;check(report['native_conditionals']<=16 and report['new_roots']==1 and report['MP_event_exponentials']<=57 and report['MP_CN_solves']==4 and report['pressure_integrals']==28 and report['MP_work_density_evaluations']==52,'boundedhistoryattribution');report.update(status='verified',stage='complete',history_attribution_verified=True,counterfactual_within_same_screens=all(x['counterfactual_within_same_screen'] for x in comparisons),original_native_time_failure_retained=True,scope='One diagnostic second-half root withonlylaggedsourcehistoryset tocoarseinitialzero. Physicalstate,powers,times andoriginalphysicalchecksheld. Thisattributestheobservedtimeerror;itdoesnotadopthistoryfreezingorclearoriginalnativefailure. No furtherresolution,newforcing,energyseed,derivative/fullglobalclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','history_attribution_verified','counterfactual_within_same_screens','attribution','native_conditionals','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
