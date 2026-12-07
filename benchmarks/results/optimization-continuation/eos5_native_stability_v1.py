"""One native EOS5 stratification and independent work-precision check."""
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
from eos5_jax_stability_v1 import stability
from eos5_column_reference_v2 import exact,functions
B=Path(__file__).resolve().parent;SP=B/'eos5-native-stability-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-native-stability-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],native_EOS_compilations=0,native_EOS_evaluations=0,native_lowpart_JVPs=0,MP_density_evaluations=0,CN_solves=0,event_integrations=0,root_evaluations=0,full_native_steps=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def snapshot(name,values):p=OUT/(name+'.npz');np.savez_compressed(p,**values);return ref(p)
try:
 checked(SPEC['producer'])
 for x in SPEC['sources']:checked(x)
 parent=load(SPEC['native_CN']);check(parent['native_residual_CN_carry_verified'],'acceptednativecarry');pspec=load(parent['specification']);temporal=load(pspec['temporal_result']);tspec=load(temporal['specification']);historical=load(tspec['historical_parent']);s=historical['response_settings'];coarse=load(tspec['coarse_result']);base=arrays(coarse['accepted_root']);profile=arrays(coarse['selected_column']['profiles']);point=arrays(pspec['point']);old=arrays(parent['inputs']);new=arrays(parent['fields']);pressure=base['pressure'].astype(float);gravity=float(s['grav']);rho=float(s['rho_0']);host=dict(old_high=old['high'],old_low=old['low'],new_high=new['high'],new_low=new['low'],pressure=pressure,d=old['d'],gravity=np.asarray(gravity),rho0=np.asarray(rho));report['inputs']=snapshot('inputs',host);check(jax.default_backend()=='cpu' and bool(jax.config.jax_enable_x64),'nativeCPUfloat64runtime');report['stage']='compiling-native-stratification';save();args=tuple(jnp.asarray(host[k]) for k in ('old_high','old_low','new_high','new_low','pressure','d','gravity','rho0'));started=time.perf_counter();compiled=jax.jit(stability).lower(*args).compile();report['native_EOS_compilations']=1;report['compilation_seconds']=time.perf_counter()-started;started=time.perf_counter();actual=compiled(*args);jax.block_until_ready(actual);report['native_EOS_evaluations']=1;report['native_lowpart_JVPs']=4;report['execution_seconds']=time.perf_counter()-started;actual={k:np.asarray(v) for k,v in actual.items()};report['fields']=snapshot('native-stratification',actual);check(all(np.isfinite(v).all() and np.all(v>0) for v in actual.values()),'finitepositivecommonpressurestability');report['stage']='independent80digit-density/work';save()
 with zipfile.ZipFile(checked(tspec['archived_sources'])) as z:text=z.read('veros/core/density/gsw.py').decode()
 check(hashlib.sha256(text.encode()).hexdigest()==historical['provenance']['source_sha256']['veros/core/density/gsw.py'],'archivedindependentEOScoefficients');mp.mp.dps=80;G=functions(text,types.SimpleNamespace(asarray=lambda x:x,sqrt=mp.sqrt,log=mp.log,maximum=max));reference=[]
 for high,low in ((old['high'],old['low']),(new['high'],new['low'])):
  T=[exact(x)+exact(y) for x,y in zip(high[0],low[0])];S=[exact(x)+exact(y) for x,y in zip(high[1],low[1])];N=[]
  for j in range(len(T)-1):
   P=exact(pressure[j]);density_lower=G['gsw_rho'](S[j+1],T[j+1],P);density_upper=G['gsw_rho'](S[j],T[j],P);report['MP_density_evaluations']+=2;N.append(-exact(gravity)/exact(rho)*(density_lower-density_upper)/exact(old['d'][j]))
  N.append(N[-1]);reference.append(N)
 mid=[(x+y)/2 for x,y in zip(*reference)];report['reference']=snapshot('80digit-stratification',dict(Nold=np.array([str(x) for x in reference[0]]),Nnew=np.array([str(x) for x in reference[1]]),Nmid=np.array([str(x) for x in mid])));weight=[exact(rho)*exact(profile['area_t'])*43200*exact(point['input_kh'][j])*exact(old['d'][j]) for j in range(len(mid)-1)];workref=sum(w*N for w,N in zip(weight,mid));work_native=sum(w*exact(actual['Nmid'][j]) for j,w in enumerate(weight));work_rounded=sum(w*exact(actual['rounded_Nmid'][j]) for j,w in enumerate(weight));report.update(independent_work_J=float(workref),native_work_J=float(work_native),native_work_error_J=float(work_native-workref),rounded_work_error_J=float(work_rounded-workref),maximum_relative_Nmid_error=float(max(abs(exact(actual['Nmid'][j])-mid[j])/mid[j] for j in range(len(mid)))));save();check(report['MP_density_evaluations']==52,'boundedindependentdensitycalls');check(abs(work_native-workref)<=mp.mpf('.01'),'originalindependentpointworkprecision');report.update(status='verified',stage='complete',native_common_pressure_stability_verified=True,scope='OneacceptednativeCNendpoint/oldcarry,common-pressureEOS5densitywithlinearcarriedlow-partcorrections. Independent80digitdensity/workprecisionpassesoriginal.01J;zeroevent/root/CN/fullnativeVerosteps. No coupledrootorparameterderivativeclaim;low-partJVPsareonlyrepresentationcorrections.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_common_pressure_stability_verified','native_work_error_J','rounded_work_error_J','maximum_relative_Nmid_error','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
