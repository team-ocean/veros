"""One actual prepared event integration in float64 versus saved80digitmoments."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import hashlib,json,time,traceback,sys
import numpy as np
sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
import mpmath as mp
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import jaxlib
from eos5_jax_event_v1 import event_moments
B=Path(__file__).resolve().parent;SP=B/'eos5-jax-event-check-v2-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-jax-event-check-v2-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',checks=[],prepared_integrations=0,CN_solves=0,EOS_calls=0,root_evaluations=0,ODE_integrations=0,native_steps=0,AD_calls=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
try:
 checked(SPEC['producer']);checked(SPEC['kernel']);dependency=load(SPEC['reference_dependency']);check(mp.__version__==dependency['version'] and all(hashlib.sha256((Path(dependency['root'])/n).read_bytes()).hexdigest()==h for n,h in dependency['source_sha256'].items()),'frozencomparisondependency');parent=load(SPEC['temporal_result']);check(parent['actual_column_paired_temporal_screen_passed'],'accepted carriedhistoryphysical/time case');point=arrays(SPEC['point']);before=arrays(SPEC['initial_carry']);oracle=arrays(SPEC['independent_reference']);coarse=load(SPEC['coarse_result']);base=arrays(coarse['accepted_root']);profile=arrays(coarse['selected_column']['profiles']);s=dict(load(SPEC['historical_parent'])['response_settings']);s.update(dt_mom=900.,dt_tracer=43200.);kb=int(profile['kbot'])-1;power=profile['eke_diss_iw'][kb:].astype(np.longdouble);debit=np.minimum(before['EKE'],np.longdouble(900)*power)*(1-8*np.longdouble(np.finfo(float).eps));rate=np.asarray(debit/np.longdouble(900),dtype=np.float64);prepared=dict(n=len(point['N']),N=point['N'].astype(np.float64),N1=point['Nnew'].astype(np.float64),M=point['M'].astype(np.float64),Q=point['Q'].astype(np.float64),bg=base['bg'].astype(np.float64),fraction=np.float64(point['fraction']),ratio=np.float64(48),source0=point['source0'].astype(np.float64));data=dict(energy=before['energy'].astype(np.float64),previous_source=before['previous_source'].astype(np.float64),h=base['h'].astype(np.float64),width=np.r_[base['d'][:-1],base['d'][-1]/2].astype(np.float64),eke_rate=rate);check(np.array_equal(prepared['source0'],prepared['M']*s['kappaM_min']+rate),'bitwise frozenpreparedsource recovery');report['input_representation_maximum_absolute_errors']={key:float(np.max(abs(before[key].astype(np.longdouble)-data[key].astype(np.longdouble)))) for key in ('energy','previous_source')};report['selected_runtime_before_gate']=dict(x64=bool(jax.config.jax_enable_x64),backend=jax.default_backend());save();check(bool(jax.config.jax_enable_x64) and jax.default_backend()=='cpu','declaredCPUfloat64runtime');report['prepared_integrations']=1;report['stage']='compiling';report['runtime']=dict(jax=jax.__version__,jaxlib=jaxlib.__version__,backend=jax.default_backend(),x64=bool(jax.config.jax_enable_x64));save();names=('N','Q','M','bg','fraction','ratio','energy','previous','h','eke_rate','total','ck','ce','mxl_min','mu_floor','mu_max');values=(prepared['N'],prepared['Q'],prepared['M'],prepared['bg'],prepared['fraction'],prepared['ratio'],data['energy'],data['previous_source'],data['h'],data['eke_rate'],900.,s['c_k'],s['c_eps'],s['mxl_min'],s['kappaM_min'],s['kappaM_max']);args=tuple(jnp.asarray(x,dtype=jnp.float64) for x in values);input_path=OUT/'jax-inputs.npz';np.savez_compressed(input_path,**{k:np.asarray(v) for k,v in zip(names,values)});report['compiled_inputs']=ref(input_path);started=time.perf_counter();compiled=jax.jit(event_moments).lower(*args).compile();report['compilation_seconds']=time.perf_counter()-started;report['stage']='compiled-primal';save();started=time.perf_counter();result=compiled(*args);jax.block_until_ready(result);report['execution_seconds']=time.perf_counter()-started;report['JAX_primal_evaluations']=1;v={k:np.asarray(value) for k,value in result.items()};check(int(v['status'])==0,'compilednativebranch/series/positiveenergy status');p=OUT/'float64-event.npz';np.savez_compressed(p,**v);report['fields']=ref(p);check(all(value.dtype==np.float64 for value in v.values() if isinstance(value,np.ndarray) and np.issubdtype(value.dtype,np.floating)),'allfloatingeventoutputsarefloat64');check(v['stage_minimum']>=0 and v['monotonicity_certified'],'strict continuouspositiveenergy');mp.mp.dps=80;comparisons=[];relative=[]
 for key in ('end','mean','mean_mu','mean_kh','heat'):
  exact_values=[mp.mpf(str(x)) for x in oracle[key]];error=[abs(mp.mpf(float(v[key][j]))-exact_values[j]) for j in range(len(exact_values))];tolerance=[mp.mpf('1e-16')+mp.mpf('1e-11')*abs(x) for x in exact_values];comparisons.append(dict(moment=key,passed=all(x<=y for x,y in zip(error,tolerance)),maximum_absolute_error=float(max(error)),maximum_original_tolerance_fraction=float(max(x/y for x,y in zip(error,tolerance)))))
  if key in ('mean_mu','mean_kh'):
   for j in range(len(exact_values) if key=='mean_mu' else len(exact_values)-1):relative.append(float(abs(mp.log(mp.mpf(float(v[key][j]))/exact_values[j]))))
 event_errors=[]
 for si in range(len(v['segment_dt'])):
  for j in range(len(data['energy'])):
   if v['segment_event_threshold'][si,j]<=0:continue
   N=mp.mpf(float(prepared['N'][j]));source=mp.mpf(float(data['previous_source'][j]));a=mp.mpf(s['c_k'])*mp.sqrt(2/N);bg=mp.mpf(float(prepared['bg'][j]));pmin=max(1,min(10,mp.mpf(6.6)*N*mp.mpf(1e-12)/source)) if source>0 else mp.mpf(10);candidates=[mp.mpf(s['kappaM_min'])/a]
   if pmin<10:middle=source/(mp.mpf(6.6)*N);candidates.extend((pmin*middle/a,10*middle/a));heatcross=(pmin if bg<=middle else 10)*bg/a
   else:heatcross=10*bg/a
   if j<len(data['energy'])-1:candidates.append(heatcross)
   target=mp.mpf(float(v['segment_event_threshold'][si,j]));boundary=min((x for x in candidates if x>0),key=lambda x:abs(x-target));event_errors.append(float(abs(mp.mpf(float(v['energy_path'][si+1,j]))-boundary)/boundary))
 report.update(original_moment_comparisons=comparisons,relative_mapping_error=max(relative),maximum_native_event_gap=max(event_errors,default=0.),segment_count=int(v['segment_count']),reference_segment_count=int(point['segment_count']),minimum_segment_Pr=float(np.min(v['segment_Pr'])));save();check(all(x['passed'] for x in comparisons),'original saved80digitmomentcriteria');check(max(relative)<=1e-13 and max(event_errors,default=0)<=1e-13,'originalmapping/eventaccuracy');report.update(status='verified',jax_native_history_event_primal_verified=True,scope='One compiledCPUJAXfloat64preparedsecond-halfcolumn integration withactualnativePrhistory. Originalsaved80digitmoment/mapping/eventcriteria andcontinuouspositivity. No newCN/EOS/root/ODE/AD/fullVerostimestep. Primalcomponentonly,notroot/carry/EOS/derivative/globaladoption support.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','jax_native_history_event_primal_verified','relative_mapping_error','maximum_native_event_gap','segment_count','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
