"""One native conditional at the saved physical empty-column mean solution."""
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
from eos5_jax_conditional_v2 import prepare
from eos5_jax_zero_start_v1 import fresh_moments
from eos5_zero_start_bounds_v2 import startup_bounds
from eos5_physical_column_audit_v2 import audit_column
from eos5_column_reference_v2 import functions,exact
B=Path(__file__).resolve().parent;SP=B/'eos5-native-zero-start-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-native-zero-start-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],native_conditionals=0,new_root_evaluations=0,MP_matrix_exponentials=0,MP_event_references=0,MP_event_exponentials=0,MP_CN_solves=0,pressure_integrals=0,MP_work_density_evaluations=0,new_AD=0)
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
 prior=load(SPEC['startup_bound']);reference=load(SPEC['reference']);check(prior['minimum_length_startup_bound_passed'] and reference['actual_EOS5_multirate_prognostic_column_verified'],'admittedemptycolumnreference');v=arrays(reference['accepted_root']);sp=load(reference['specification']);fund=load(sp['funding_result']);fs=load(fund['specification']);earlier=load(fs['increment_result']);es=load(load(load(earlier['specification'])['energy_result'])['specification']);historical=load(es['historical_parent']);floor=load(es['floor_result']);s=historical['response_settings'];profile=arrays(floor['selected_column']['profiles']);n=len(v['h']);high=np.stack([v[k] for k in ('T0','S0','U0','V0')]);width=profile['dzw'][int(profile['kbot'])-1:].copy();width[-1]/=2;rate=np.asarray(v['EKE_debit']/L(s['dt_mom']),dtype=float);host=dict(high=high,low=np.zeros_like(high),mu=v['mu'],kh=v['kh'],h=v['h'],d=v['d'],pressure=v['pressure'],width=width,bg=v['bg'],energy=np.zeros(n),previous=np.zeros(n),eke_rate=rate,dt_mom=np.asarray(s['dt_mom']),dt_tracer=np.asarray(s['dt_tracer']),gravity=np.asarray(s['grav']),rho0=np.asarray(s['rho_0']),ck=np.asarray(s['c_k']),ce=np.asarray(s['c_eps']),mxl_min=np.asarray(s['mxl_min']),mu_floor=np.asarray(s['kappaM_min']),mu_max=np.asarray(s['kappaM_max']),alpha_tke=np.asarray(s['alpha_tke']));weights=np.asarray(L(s['rho_0'])*L(profile['area_t'])*width.astype(L)*L(s['dt_tracer']),dtype=float);args=tuple(jnp.asarray(host[k]) for k in host);report['inputs']=snapshot('inputs',host);report['work_weights']=snapshot('work-weights',dict(weights=weights))
 def native(*values):
  cn,z,event_args=prepare(*values);event=fresh_moments(*event_args,jnp.asarray(weights));out={k:event[k] for k in ('end','mean','mean_mu','mean_kh','heat')};out.update({k:z[k] for k in ('N','Nold','Nnew','M','Q','fraction','source0')});out.update(cn_delta=cn['delta'],cn_high=cn['high'],cn_low=cn['low'],input_mu=values[2],input_kh=values[3],incoming_energy=values[9],work=jnp.vdot(jnp.asarray(weights),z['N']*event['mean_kh']));return out,event
 report['stage']='native-empty-column-conditional';save();out,event=jax.jit(native)(*args);jax.block_until_ready((out,event));report['native_conditionals']=1;out,event=host_tree(out),host_tree(event);report['primal']=snapshot('native-empty-column',out);report['certificate']=snapshot('native-startup-certificate',event);residual=np.r_[np.log(out['mean_mu']/host['mu']),np.log(out['mean_kh'][:-1]/host['kh'][:-1])];report['root_residual']=float(np.max(abs(residual)));save();check(int(event['status'])==0 and bool(event['minimum_length_error_certified']),'nativezeroenergyadmissionanderrorcertificate')
 comparisons=[]
 for key in ('end','mean','mean_mu','mean_kh','heat'):
  error=abs(out[key].astype(L)-v[key].astype(L));bound=L('1e-16')+L('1e-11')*abs(v[key].astype(L));comparisons.append(dict(moment=key,passed=bool(np.all(error<=bound)),maximum_difference=float(np.max(error))));report['saved_full_native_law_moment_comparisons']=comparisons;save();check(comparisons[-1]['passed'],'originalsavedfull-lawstartupmoment '+key)
 report['stage']='independent-native-parameter-startup-bound';save();mp.mp.dps=80;shadow=dict(v,N=out['N'],M=out['M'],Q=out['Q'],fraction=out['fraction'],EKE_debit=L(s['dt_mom'])*host['eke_rate'].astype(L));proof=startup_bounds(shadow,s,profile,report,check);report['prepared_parameter_startup_bound']=snapshot('80digit-native-startup-bound',{k:np.asarray([str(x) for x in proof[k]]) for k in ('end_error','mean_error','kh_error','heat_error','bank_error','upper')});checks=[all(exact(event[a][j])>=proof[b][j] for j in range(n)) for a,b in (('upper_energy','upper'),('end_error','end_error'),('mean_error','mean_error'),('kh_error','kh_error'),('heat_error','heat_error'),('bank_defect_bound','bank_error'))];report['native_work_bound_J']=float(event['work_error_bound_J']);save();check(all(checks) and exact(event['work_error_bound_J'])>=proof['work_error'],'nativeerrorboundsconservativeagainst80digitpreparedproof');trace=dict(segment_count=np.asarray(1),segment_dt=np.asarray([s['dt_mom']]),segment_event_threshold=np.zeros((1,n)),energy_path=np.stack((np.zeros(n),out['end'])),status=np.asarray(0),continuous_branch_certified=np.asarray(True),stage_minimum=np.asarray(0.));entry=dict(accepted=report['primal'],accepted_trace=snapshot('native-empty-trace',trace));report['physical']=entry;before=dict(zip(('T','S','U','V'),high));before.update(high=high,low=np.zeros_like(high),energy=np.zeros(n),EKE=v['EKE_initial'],previous_source=np.zeros(n),elapsed_source=np.asarray(0.),elapsed_tracer=np.asarray(0.))
 with zipfile.ZipFile(checked(floor['archived_sources'])) as z:text=z.read('veros/core/density/gsw.py').decode()
 check(hashlib.sha256(text.encode()).hexdigest()==historical['provenance']['source_sha256']['veros/core/density/gsw.py'],'archivedphysicalEOS');G=functions(text,types.SimpleNamespace(asarray=lambda x:x,sqrt=mp.sqrt,log=mp.log,maximum=max));F=functions(text,np)
 for k in list(F):
  if k=='rho0' or (k.startswith('v') and k[1:].isdigit()):F[k]=L(F[k])
 report['stage']='independent-physical-reconstruction';save();carry=audit_column(entry,out,trace,host,before,s,profile,G,F,report,check,save,snapshot,arrays,SPEC['PE_recovery_bound_J'],'empty-native');combined=exact(entry['local_bank_error'])+max(proof['bank_error']);report['combined_native_and_minimumlength_bank_bound']=float(combined);save();check(combined<=exact(entry['local_bank_bound']),'original500epsbankincludingminimumlengthbound');check(report['native_conditionals']==1 and report['MP_matrix_exponentials']==1 and report['MP_event_references']==1 and report['MP_CN_solves']==4 and report['pressure_integrals']==28 and report['MP_work_density_evaluations']==52,'boundednativeemptyconditionalandaudits');root_pass=report['root_residual']<=1e-13;report.update(status='verified',stage='complete',native_zero_start_conditional_verified=True,native_zero_start_physical_step_verified=root_pass,scope='One native actual98E/2ScolumnconditionalfromexactzeroTKE/priorhistory,unchangedfiniteEKE/means/clocks. Minimumlengthdifferenceboundedatoriginalmoment/work/bankcriteriausingindependentpreparedparameterproof;full-lawsavedmomentsandindependentCN/EOS/source/budgetchecks pass. Physicalstepclaimrequiresoriginal1e-13meanresidual. No newroot,AD,longertrajectory/globalinitialization/adoptionclaim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_zero_start_conditional_verified','native_zero_start_physical_step_verified','root_residual','native_work_bound_J','combined_native_and_minimumlength_bank_bound','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
