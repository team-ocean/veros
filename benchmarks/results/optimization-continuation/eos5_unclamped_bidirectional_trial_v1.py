"""Compare two friction-history laws from one independently checked endpoint."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import json,hashlib,time as clock,traceback,sys,ast
import numpy as np
B=Path(__file__).resolve().parent;SP=B/'eos5-unclamped-bidirectional-trial-v1-specification.json';SPEC=json.loads(SP.read_text());sys.path.insert(0,SPEC['worktree']);sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps');p=Path(SPEC['configuration']['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==SPEC['configuration']['sha256'];fn=next(x for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='configure');exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),globals());configure('cpu')
import mpmath as mp
mp.mp.dps=80
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.prepared_column_native import prepare
from benchmarks.ad_demos.prepared_column_events import integrate_floored_history as candidate_event
from eos5_candidate_history_reference_v1 import reference_mapping as current_reference
from eos5_preceding_shear_reference_v1 import reference_mapping as preceding_reference
from eos5_jax_preceding_shear_events_v2 import integrate as preceding_event
from eos5_preceding_shear_ode_v1 import integrate as preceding_ode
from eos5_candidate_history_ode_v1 import integrate as full_law_ode
from eos5_physical_column_audit_v2 import audit_column
from eos5_column_reference_v2 import functions
import types,zipfile

OUT=B/'eos5-unclamped-bidirectional-trial-v1-cpu';OUT.mkdir(exist_ok=False);START=clock.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],root_trials=[],native_conditionals=0,native_JVP_products=0,root_iterates=0,physical_roots=0,MP_event_references=0,MP_event_exponentials=0,MP_CN_solves=0,pressure_integrals=0,MP_work_density_evaluations=0,full_law_ODEs=0,new_AD=0)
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
 parent=load(SPEC['parent']);first=load(SPEC['first_step']);selection=load(SPEC['selection']);profile=arrays(selection['selected']['profiles']);historical=load(SPEC['historical_parent']);settings=dict(historical['response_settings'],dt_mom=900.,dt_tracer=43200.);host=arrays(parent['inputs']);frozen=arrays(parent['root_trials'][-1]['point']);lagged_shear=arrays(parent['lagged_shear'])['lagged_shear'];host.update(mu=frozen['input_mu'],kh=frozen['input_kh']);n=len(host['h']);args=tuple(jnp.asarray(host[k]) for k in host);weights=arrays(first['weights'])['weights'];label='frozen_rejected_trial';report['inputs']=snapshot('inputs',host)
 def evaluate(q):
  values=list(args);values[2]=args[2]*jnp.exp(q[:n]);values[3]=jnp.concatenate((args[3][:-1]*jnp.exp(q[n:]),jnp.zeros(1,dtype=q.dtype)));cn,z,event_args=prepare(*values);event_args=list(event_args);event_args[7]=jnp.asarray(lagged_shear);event=preceding_event(*event_args);out={key:event[key] for key in ('end','mean','mean_mu','mean_kh','heat')};out.update({key:z[key] for key in ('N','Nold','Nnew','M','Q','fraction','source0')});out.update(residual=jnp.concatenate((jnp.log(event['mean_mu']/values[2]),jnp.log(event['mean_kh'][:-1]/values[3][:-1]))),work=jnp.vdot(jnp.asarray(weights),z['N']*event['mean_kh']),cn_delta=cn['delta'],cn_high=cn['high'],cn_low=cn['low'],input_mu=values[2],input_kh=values[3],incoming_energy=values[9]);return out,event
 q=jnp.zeros(2*n-1,dtype=jnp.float64);compiled=jax.jit(evaluate).lower(q).compile();out,event=compiled(q);jax.block_until_ready((out,event));out,event=host_tree(out),host_tree(event);report['native_conditionals']+=1;report.update(accepted=snapshot('conditional',out),accepted_event=snapshot('events',event));check(int(event['status'])==0 and bool(event['continuous_branch_certified']),'bidirectionalintervalcertification');count=int(event['segment_count']);v={k:out[k] for k in ('N','M','Q','fraction','end','mean','mean_mu','mean_kh','heat')};v.update(segment_dt=event['segment_dt'][:count],segment_probe=(event['energy_path'][:count]+event['energy_path'][1:count+1])/2,segment_event_threshold=event['segment_event_threshold'][:count]);data=dict(lagged_shear=lagged_shear,eke_rate=host['eke_rate']);reference,comparisons,relative,event_gap=preceding_reference(v,host['energy'],data,settings,host['bg'],float(host['dt_mom']));report.update(independent_moments=comparisons,relative_mapping_error=max(relative),event_gap=event_gap,MP_event_references=1,MP_event_exponentials=count,event_segments=count);check(all(x['passed'] for x in comparisons) and max(relative)<=1e-13 and event_gap<=1e-13,'originalindependentmomentsmappingandeventprecision');report['ODEs']=[]
 for method in ('DOP853','RK45'):
  values,stats=preceding_ode(host,out,method,6000,lagged_shear=lagged_shear);report['full_law_ODEs']+=1;checks=[]
  for key,true in values.items():
   diff=abs(out[key].astype(L)-true.astype(L));tol=L('1e-16')+L('1e-11')*abs(true.astype(L));checks.append(dict(moment=key,passed=bool(np.all(diff<=tol))));check(checks[-1]['passed'],'independentfull-law '+method+'/'+key)
  report['ODEs'].append(dict(**stats,comparisons=checks));save()
 report.update(status='verified',stage='complete',bidirectional_frozen_trial_verified=True,scope='Theunchangedrejectedtrialnowhascertifiedupwardbackgroundcrossingandoriginalindependentmoment/mapping/eventprecision.Nophysicalrootorcontrolresponseclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','bidirectional_frozen_trial_verified','event_segments','event_gap','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
