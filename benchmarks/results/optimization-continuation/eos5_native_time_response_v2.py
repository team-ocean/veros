"""Matched-duration native physical response with updated half-step histories."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import json,hashlib,time,traceback,sys,types,zipfile
import numpy as np
sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
import mpmath as mp
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
from eos5_jax_implicit_map_v1 import quantities
from eos5_physical_column_audit_v2 import audit_column
from eos5_column_reference_v2 import functions
from eos5_increment_column_v1 import conjugates
B=Path(__file__).resolve().parent;SP=B/'eos5-native-time-response-v2-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-native-time-response-v2-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],cases=[],native_compilations=0,native_map_evaluations=0,physical_roots=0,MP_event_references=0,MP_event_exponentials=0,MP_CN_solves=0,pressure_integrals=0,MP_work_density_evaluations=0,new_AD_calls=0,full_native_steps=0)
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
 coarse=load(SPEC['coarse_finite']);implicit=load(SPEC['implicit_result']);check(coarse['native_finite_physical_prediction_verified'] and implicit['native_local_implicit_response_verified'],'acceptedcoarsephysicalresponse');ispec=load(implicit['specification']);native=load(ispec['native_primal']);host0=arrays(native['inputs']);native_base=arrays(implicit['primal']);linear=arrays(implicit['implicit_solution']);J=linear['J'];nspec=load(native['specification']);cn_parent=load(nspec['native_CN']);cnspec=load(cn_parent['specification']);initial=arrays(cnspec['initial']);temporal=load(cnspec['temporal_result']);tspec=load(temporal['specification']);historical=load(tspec['historical_parent']);coarse_parent=load(tspec['coarse_result']);profile=arrays(coarse_parent['selected_column']['profiles']);s0=historical['response_settings'];rho=L(s0['rho_0']);area=L(profile['area_t']);bank_weights=rho*area*host0['width'].astype(L);kb=int(profile['kbot'])-1;power=profile['eke_diss_iw'][kb:].astype(L);check(np.all(power>=0),'nonnegativecapturedEKEpower');pe_bound=SPEC['PE_recovery_bound_J'];mp.mp.dps=80
 with zipfile.ZipFile(checked(tspec['archived_sources'])) as z:text=z.read('veros/core/density/gsw.py').decode()
 check(hashlib.sha256(text.encode()).hexdigest()==historical['provenance']['source_sha256']['veros/core/density/gsw.py'],'archivedindependentEOS');G=functions(text,types.SimpleNamespace(asarray=lambda x:x,sqrt=mp.sqrt,log=mp.log,maximum=max));F=functions(text,np)
 for name in list(F):
  if name=='rho0' or (name.startswith('v') and name[1:].isdigit()):F[name]=L(F[name])
 # Coarse zero-control observers reuse the verified endpoint and finite-energy reference.
 prior_cn=arrays(cn_parent['fields']);check(np.array_equal(native_base['cn_high'],prior_cn['high']) and np.array_equal(native_base['cn_low'],prior_cn['low']),'coarsezerocontrolCNlineage');old=host0['high'].astype(L)+host0['low'].astype(L);AT,AS=conjugates(old[0],old[1],native_base['cn_delta'][0],native_base['cn_delta'][1],host0['pressure'],F,8);kh0=host0['kh'].astype(L);fluxT=kh0[:-1]*np.diff(old[0]+native_base['cn_delta'][0].astype(L)/2)/host0['d'][:-1].astype(L);fluxS=kh0[:-1]*np.diff(old[1]+native_base['cn_delta'][1].astype(L)/2)/host0['d'][:-1].astype(L);pe_flux=rho*area*L(43200)*np.sum((AT[:-1]-AT[1:])*fluxT+(AS[:-1]-AS[1:])*fluxS);CNwork=np.sum(L(43200)*kh0*native_base['N'].astype(L)*bank_weights);base_metrics=dict(mixing_work_J=float(native_base['work']),dissipation_J=float(np.sum(L(900)*native_base['heat'].astype(L)*bank_weights)),friction_credit_J=float(np.sum(L(900)*native_base['M'].astype(L)*native_base['mean_mu'].astype(L)*bank_weights)),finite_enthalpy_change_J=cn_parent['native_finite_enthalpy_J'],nonlinear_pressure_conversion_J=float(pe_flux-CNwork),physical_TKE_final_J=float(np.sum(native_base['end'].astype(L)*bank_weights)));coarse_metrics={0.:base_metrics};coarse_points={0.:dict(host0)}
 for c in coarse['cases']:
  if c['beta'] in (.001,-.001):coarse_metrics[c['beta']]={k:c[k] for k in base_metrics};coarse_points[c['beta']]=arrays(c['accepted'])
 weights=np.asarray(rho*area*host0['width'].astype(L)*L(21600),dtype=float);n=len(host0['mu']);names=tuple(host0)
 def physical(q,values,weight):
  out,trace=quantities(q,jnp.asarray(0.,dtype=q.dtype),values,weight);out=dict(out);out.update(input_mu=values[2]*jnp.exp(q[:n]),input_kh=jnp.concatenate((values[3][:-1]*jnp.exp(q[n:]),jnp.zeros(1,dtype=q.dtype))),incoming_energy=values[9]);return out,trace
 sample=dict(host0,dt_mom=np.asarray(450.),dt_tracer=np.asarray(21600.));sample_args=tuple(jnp.asarray(sample[k]) for k in names);report['stage']='compiling-fine-physical-map';save();started=time.perf_counter();compiled=jax.jit(physical).lower(jnp.zeros(2*n-1),sample_args,jnp.asarray(weights)).compile();report.update(native_compilations=1,compilation_seconds=time.perf_counter()-started);fine_metrics={};response_decisions=[];allocation_decisions=[]
 # Resume the two completed cases without evaluating their maps or audits again.
 previous=load(SPEC['partial_result']);check(previous['physical_roots']==4 and all(c['passed'] for c in previous['checks']),'completedpartialchecks')
 for c in previous['cases']:fine_metrics[c['beta']]=c['fine_totals_J']
 fine_change=L(fine_metrics[.001]['mixing_work_J'])-L(fine_metrics[0.]['mixing_work_J']);coarse_change=L(coarse_metrics[.001]['mixing_work_J'])-L(coarse_metrics[0.]['mixing_work_J']);shift=fine_change-coarse_change;response_allowance=6*pe_bound;passed=bool(abs(shift)+response_allowance<=SPEC['response_budget_J']);check(passed,'savedpositivecontrolresponseaccuracy')
 response_decisions=[dict(beta=.001,coarse_change_J=float(coarse_change),fine_change_J=float(fine_change),shift_J=float(shift),allowance_J=response_allowance,budget_J=SPEC['response_budget_J'],passed=passed)]
 allocation_decisions=previous['allocation_decisions'];report.update(cases=previous['cases'],physical_roots=previous['physical_roots'],native_map_evaluations=previous['native_map_evaluations'],response_decisions=response_decisions,allocation_decisions=allocation_decisions,resumed_checks=previous['checks'],partial_result=SPEC['partial_result'],resumption='JSON Boolean serialization repair only;reuse all four completed roots/audits. Same numerical method,aggregate map/root/independent-call caps and accuracy budgets. One recompilation needed after worker exit.')
 for k in ('MP_event_references','MP_event_exponentials','MP_CN_solves','pressure_integrals','MP_work_density_evaluations'):report[k]=previous[k]
 for beta in (-.001,):
  coarse_point=coarse_points[beta];before={k:np.asarray(v).copy() for k,v in initial.items()};before.update(high=host0['high'].copy(),low=host0['low'].copy(),energy=(host0['energy'] if beta==0 else coarse_point['incoming_energy']).copy(),previous_source=host0['previous'].copy());mu_guess=(host0['mu'] if beta==0 else coarse_point['input_mu']).copy();kh_guess=(host0['kh'] if beta==0 else coarse_point['input_kh']).copy();case=dict(beta=beta,halves=[]);report['cases'].append(case);save()
  for phase in (1,2):
   label=str(beta)+'-half-'+str(phase);debit=np.minimum(before['EKE'].astype(L),L(450)*power)*(1-8*L(np.finfo(float).eps));rate=np.asarray(debit/L(450),dtype=float);host=dict(host0,high=before['high'],low=before['low'],mu=mu_guess,kh=kh_guess,energy=np.asarray(before['energy'],dtype=float),previous=np.asarray(before['previous_source'],dtype=float),eke_rate=rate,dt_mom=np.asarray(450.),dt_tracer=np.asarray(21600.));s=dict(s0,dt_mom=450.,dt_tracer=21600.);values=tuple(jnp.asarray(host[k]) for k in names);entry=dict(phase=phase,initial=snapshot('beta-'+label+'-initial',before),inputs=snapshot('beta-'+label+'-inputs',host),trials=[]);case['halves'].append(entry);q=np.zeros(2*n-1);previous_eligible=None;report['stage']='fine-root-'+label;save()
   for request in range(1,17):
    check(report['native_map_evaluations']<96,'totalfinephysicalmapcap');out,trace=compiled(jnp.asarray(q),values,jnp.asarray(weights));jax.block_until_ready((out,trace));report['native_map_evaluations']+=1;out,trace=host_tree(out),host_tree(trace);residual=out['residual'].copy();correction=-np.linalg.solve(J,residual);err=float(np.max(abs(residual)));CNwork=np.sum(weights.astype(L)*out['input_kh'].astype(L)*out['N'].astype(L));gap=abs(L(out['work'])-CNwork);eligible=err<=1e-13 and gap<=L('.01');trial=dict(request=request,residual=err,work_consistency_gap_J=float(gap),point=snapshot('beta-'+label+'-request-'+str(request),dict(q=q.copy(),**out)),trace=snapshot('beta-'+label+'-trace-'+str(request),trace));entry['trials'].append(trial);save();check(int(trace['status'])==0 and bool(trace['continuous_branch_certified']) and np.all(out['end']>0),'strictfinephysicalevent '+label)
    if eligible and previous_eligible is not None:
     delta=abs(L(out['work'])-L(previous_eligible['work']));entry.update(tighter_solve_work_change_J=float(delta),coarser_accepted=previous_eligible['fields'])
     if delta<=L('.01'):entry.update(accepted=trial['point'],accepted_trace=trial['trace'],root_residual=err,native_map_evaluations=request);break
    previous_eligible=dict(work=out['work'].copy(),fields=trial['point']) if eligible else None;q=(q+correction).copy()
   else:raise AssertionError('fine root cap '+label)
   report['physical_roots']+=1;report['stage']='independent-fine-audit-'+label;save();before=audit_column(entry,out,trace,host,before,s,profile,G,F,report,check,save,snapshot,arrays,pe_bound,label);mu_guess=out['input_mu'].copy();kh_guess=out['input_kh'].copy()
  check(float(before['elapsed_source'])==float(initial['elapsed_source'])+900 and float(before['elapsed_tracer'])==float(initial['elapsed_tracer'])+43200,'matchedtotalclocks '+str(beta));totals={key:sum(half[key] for half in case['halves']) for key in base_metrics if key!='physical_TKE_final_J'};totals['physical_TKE_final_J']=case['halves'][-1]['physical_TKE_final_J'];fine_metrics[beta]=totals;case['fine_totals_J']=totals;diff={k:totals[k]-coarse_metrics[beta][k] for k in totals};allowance=3*pe_bound;alloc_pass=all(abs(x)+allowance<=SPEC['allocation_budget_J'] for x in diff.values());alloc_miss=any(abs(x)-allowance>SPEC['allocation_budget_J'] for x in diff.values());check(alloc_pass or alloc_miss,'allocationdecisionsafelyresolved '+str(beta));allocation_decisions.append(dict(beta=beta,differences_J=diff,allowance_J=allowance,budget_J=SPEC['allocation_budget_J'],passed=alloc_pass));report['allocation_decisions']=allocation_decisions;save()
  if alloc_miss:report.update(status='verified',stage='complete',matched_time_response_screen_passed=False,scientific_miss='Inherited allocation accuracy missed at beta '+str(beta));break
  if beta!=0:
   fine_change=L(totals['mixing_work_J'])-L(fine_metrics[0.]['mixing_work_J']);coarse_change=L(coarse_metrics[beta]['mixing_work_J'])-L(coarse_metrics[0.]['mixing_work_J']);shift=fine_change-coarse_change;response_allowance=6*pe_bound;passed=bool(abs(shift)+response_allowance<=SPEC['response_budget_J']);missed=bool(abs(shift)-response_allowance>SPEC['response_budget_J']);check(passed or missed,'responsedecisionsafelyresolved '+str(beta));response_decisions.append(dict(beta=beta,coarse_change_J=float(coarse_change),fine_change_J=float(fine_change),shift_J=float(shift),allowance_J=response_allowance,budget_J=SPEC['response_budget_J'],passed=passed));report['response_decisions']=response_decisions;save()
   if missed:report.update(status='verified',stage='complete',matched_time_response_screen_passed=False,scientific_miss='Response accuracy missed at beta '+str(beta));break
 else:report.update(status='verified',stage='complete',matched_time_response_screen_passed=True)
 check(report['native_map_evaluations']<=96 and report['physical_roots']<=6 and report['MP_CN_solves']==4*report['physical_roots'] and report['pressure_integrals']==28*report['physical_roots'] and report['MP_work_density_evaluations']==52*report['physical_roots'],'boundedfinephysicalandindependentcalls');report.update(scope='Oneactualcolumn/matched900s43200sphysicalhorizon,coarseversustwo450s21600ssteps,baselineandoriginalsigned.001control. CompletepairedCNcarry/TKE/EKE/generatedfrictionsourcehistory/clocksupdatedbetweenhalves. Inherited1%initial-bankallocationcriterionandnewfrozen1%ofpre-refinementpredictionresponsebudgetwithconservativePEallowances. Verifiedscientificmissremainsnegative;noautomaticfurtherrefinement,continuum/fullVerosstep/global/inferenceclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','matched_time_response_screen_passed','scientific_miss','physical_roots','native_map_evaluations','response_decisions','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
