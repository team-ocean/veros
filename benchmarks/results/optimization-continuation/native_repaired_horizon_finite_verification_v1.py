"""Independent full physical-carry differences and finite native mixing prediction."""
from pathlib import Path
import json,hashlib,time,traceback
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'native-repaired-horizon-finite-verification-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-repaired-horizon-finite-verification-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',checks=[],native_evaluations=0,AD_calls=0,FD=[],grouped_FD=[])
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name

try:
 checked(SPEC['producer']);batch=json.loads(checked(SPEC['native_batch']).read_text());matched=json.loads(checked(SPEC['matched']).read_text());baseline_steps=json.loads(checked(SPEC['baseline_trajectory']).read_text())['cases'][:2];base=json.loads(checked(matched['baseline_native']).read_text());baseline_steps=baseline_steps+[dict(native=matched['baseline_native'],physical_audit=matched['baseline_audit'])]
 check(batch['status']=='measured' and len(batch['cases'])==4 and matched['matched_active_baseline_and_tangent_verified'],'matched physical/tangent prerequisites')
 t=read(matched['carry_tangent']);baseline=read(base['endpoint']);gradient=L(str(matched['cumulative_work_derivative_J']));values={};work_values={}
 def cumulative(steps):
  total=L(0)
  for step in steps:
   raw=json.loads(checked(step['native']).read_text());audit_ref=step.get('physical_audit',step.get('audit'));audit=json.loads(checked(audit_ref).read_text());check(audit['status']=='verified' and audit['complete_native_capped_primal_verified'],'independent interval physical gates')
   a=read(raw['initial']);b=read(raw['endpoint']);s=raw['settings'];r=(slice(2,-2),slice(2,-2));width=a['dzw'].astype(L).copy();width[-1]/=2;volume=a['area_t'][r].astype(L)[...,None]*width;n=b['research_capped_nmid'][r].astype(L).copy();n[...,-1]=0
   work=L(s['rho_0'])*L(s['dt_mom'])*np.sum(b['kappaM'][r].astype(L)*n*volume);check(abs(work-L(audit['mixing_work_J']))<=L('.01'),'saved longdouble work matches accepted point audit');total+=work
  return total
 baseline_work=cumulative(baseline_steps);report['cumulative_baseline_work_J']=float(baseline_work)
 for row in batch['cases']:
  steps=[dict(native=row['prefix_native'],physical_audit=row['prefix_audit'])]+row['steps'];endpoint=read(json.loads(checked(steps[-1]['native']).read_text())['endpoint']);epsilon=row['epsilon'];sign=row['sign'];values[(epsilon,sign)]=endpoint;work_values[(epsilon,sign)]=cumulative(steps);change=work_values[(epsilon,sign)]-baseline_work;prediction=L(sign)*L(str(epsilon))*gradient;report['FD'].append(dict(control=row['control'],epsilon=epsilon,sign=sign,actual_work_change_J=float(change),predicted_change_J=float(prediction),remainder_J=float(abs(change-prediction)),prediction_error_fraction=float(abs(change-prediction)/abs(prediction)),native=steps[-1]['native']));trace=endpoint['research_capped_trace'];old=baseline['research_capped_trace'];active=trace[:,1]>0
  check(all(np.array_equal(trace[:,i],old[:,i]) for i in (0,1,3,5)) and np.all(trace[active,2]>=0) and np.max(trace[active,2])<.9**8,'original perturbed adaptive acceptance/step-size path')
 physical_fields=[n for n in t if n!='research_capped_trace'];check(len(physical_fields)==163,'complete163physicalfloatingcarryfieldset');trace_columns=[0,1,3,4,5]
 for epsilon in SPEC['FD_scales']:
  plus,minus=values[(epsilon,1)],values[(epsilon,-1)];ratios={}
  for name in physical_fields:
   difference=(plus[name]-minus[name])/(2*epsilon);bound=SPEC['criteria']['FD_absolute']+SPEC['criteria']['FD_relative']*np.linalg.norm(t[name]);ratios[name]=float(np.linalg.norm(difference-t[name])/bound)
  trace_difference=(plus['research_capped_trace'][:,trace_columns]-minus['research_capped_trace'][:,trace_columns])/(2*epsilon);trace_target=t['research_capped_trace'][:,trace_columns];trace_ratio=float(np.linalg.norm(trace_difference-trace_target)/(SPEC['criteria']['FD_absolute']+SPEC['criteria']['FD_relative']*np.linalg.norm(trace_target)));raw_error_difference=(plus['research_capped_trace'][:,2]-minus['research_capped_trace'][:,2])/(2*epsilon);raw_error_target=t['research_capped_trace'][:,2];diagnostic_ratio=float(np.linalg.norm(raw_error_difference-raw_error_target)/(SPEC['criteria']['FD_absolute']+SPEC['criteria']['FD_relative']*np.linalg.norm(raw_error_target)));work_fd=(work_values[(epsilon,1)]-work_values[(epsilon,-1)])/(2*L(str(epsilon)));work_ratio=float(abs(work_fd-gradient)/(L(str(SPEC['criteria']['FD_absolute']))+L(str(SPEC['criteria']['FD_relative']))*abs(gradient)));entry=dict(epsilon=epsilon,physical_field_error_to_tolerance=ratios,maximum_physical_field_error_to_tolerance=max(ratios.values()),worst_physical_field=max(ratios,key=ratios.get),other_trace_columns_error_to_tolerance=trace_ratio,normalized_error_estimate_diagnostic_error_to_tolerance=diagnostic_ratio,normalized_error_estimate_diagnostic_accuracy_claimed=False,work_FD_J=float(work_fd),work_error_to_tolerance=work_ratio);report['grouped_FD'].append(entry);save();check(max(ratios.values())<=1 and trace_ratio<=1 and work_ratio<=1,'original full physical-carry/work signed-difference criteria')
 orders=[]
 for sign in (-1,1):
  pair=[next(v for v in report['FD'] if v['epsilon']==e and v['sign']==sign) for e in SPEC['FD_scales']];order=float(np.log(pair[1]['remainder_J']/pair[0]['remainder_J'])/np.log(SPEC['FD_scales'][1]/SPEC['FD_scales'][0]));orders.append(dict(sign=sign,order=order,passed=order>=SPEC['criteria']['minimum_Taylor_order']))
 positive=next(v for v in report['FD'] if v['epsilon']==.001 and v['sign']==1);report.update(Taylor_orders=orders,positive_useful_point=positive,native_work_gradient_J=float(gradient));save();check(all(v['passed'] for v in orders) and positive['prediction_error_fraction']<=SPEC['criteria']['maximum_prediction_error_fraction'],'original native finite Taylor/useful-prediction criteria');report.update(status='verified',native_circulation_finite_prediction_verified=True,complete_physical_FD_fields=163,complete_input_adjoint_verified=False,complete_checkpoint_replay_verified=False,decision='The explicit ample-prefix/repaired-active three-interval map passes the original physical signed-state differences, cumulative-work Taylor and useful-prediction criteria at both original circulation scales. Full-window reverse/replay and paired time/spatial accuracy remain open. Normalized RK error diagnostic accuracy is unsupported. No broader control, branch boundary, inference or adoption claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','native_circulation_finite_prediction_verified','Taylor_orders','positive_useful_point','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
