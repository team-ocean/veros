"""One native carried CN comparison against independent 80-digit solves."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import json,hashlib,time,traceback,sys,zipfile,types
import numpy as np
sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
import mpmath as mp
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
from eos5_jax_cn_carry_v1 import increments
from eos5_column_reference_v2 import exact,cn,finite_energy,functions
B=Path(__file__).resolve().parent;SP=B/'eos5-native-cn-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-native-cn-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],native_CN_compilations=0,native_CN_evaluations=0,MP_CN_solves=0,pressure_integrals=0,event_integrations=0,root_evaluations=0,AD_calls=0,full_native_steps=0)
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
 for v in SPEC['sources']:checked(v)
 dependency=load(SPEC['dependency']);check(mp.__version__==dependency['version'] and all(hashlib.sha256((Path(dependency['root'])/n).read_bytes()).hexdigest()==h for n,h in dependency['source_sha256'].items()),'pinnedindependent80digitdependency');parent=load(SPEC['temporal_result']);check(parent['actual_column_paired_temporal_screen_passed'],'acceptedphysicalandtemporalscope');point=arrays(SPEC['point']);before=arrays(SPEC['initial']);tspec=load(parent['specification']);coarse=load(tspec['coarse_result']);base=arrays(coarse['accepted_root']);profile=arrays(coarse['selected_column']['profiles']);historical=load(tspec['historical_parent']);s=historical['response_settings'];rho=L(s['rho_0']);area=L(profile['area_t']);h=base['h'].astype(float);d=base['d'].astype(float);p=base['pressure'];mu=point['input_mu'].astype(float);kh=point['input_kh'].astype(float);old=np.stack([before[k].astype(L) for k in ('T','S','U','V')]);high=old.astype(float);low=(old-high.astype(L)).astype(float);check(np.array_equal(high.astype(L)+low.astype(L),old),'incominghigh/lowexactlypreservesacceptedcarry');coefficient=np.stack((kh,kh,mu,mu));dt=np.array([43200.,43200.,900.,900.]);host=dict(high=high,low=low,coefficient=coefficient,h=h,d=d,dt=dt);report['inputs']=snapshot('inputs',host);check(jax.default_backend()=='cpu' and bool(jax.config.jax_enable_x64),'nativeCPUfloat64runtime');report['stage']='compiling-native-CN';save();args=tuple(jnp.asarray(host[k]) for k in ('high','low','coefficient','h','d','dt'));started=time.perf_counter();compiled=jax.jit(increments).lower(*args).compile();report['native_CN_compilations']=1;report['compilation_seconds']=time.perf_counter()-started;started=time.perf_counter();actual=compiled(*args);jax.block_until_ready(actual);report['native_CN_evaluations']=1;report['execution_seconds']=time.perf_counter()-started;actual={k:np.asarray(v) for k,v in actual.items()};report['fields']=snapshot('native-CN',actual);check(all(np.isfinite(v).all() for v in actual.values()),'finitefourfieldnativeincrements');report['stage']='independent-CN-reference';save();mp.mp.dps=80;expected=[];comparisons=[];inventories=[]
 for i,key in enumerate(('T','S','U','V')):
  reference=cn(old[i],coefficient[i],h,d,float(dt[i]));report['MP_CN_solves']+=1;expected.append(reference);native=[exact(a)+exact(b) for a,b in zip(actual['high'][i],actual['low'][i])];errors=[abs(a-b) for a,b in zip(native,reference)];bounds=[mp.mpf('1e-11')+mp.mpf('1e-12')*abs(x) for x in reference];comparisons.append(dict(field=key,passed=all(x<=y for x,y in zip(errors,bounds)),maximum_absolute_error=float(max(errors)),original_tolerance_fraction=float(max(x/y for x,y in zip(errors,bounds)))));change=sum(exact(h[j])*(native[j]-exact(old[i,j])) for j in range(len(h)));scale=max(mp.mpf(1),sum(abs(exact(h[j])*exact(old[i,j])) for j in range(len(h))));inventories.append(dict(field=key,relative_error=float(abs(change)/scale),passed=abs(change)<=mp.mpf('1e-12')*scale));save();check(comparisons[-1]['passed'] and inventories[-1]['passed'],'originalCNandinventory '+key)
 report.update(original_CN_comparisons=comparisons,inventory_checks=inventories,reference=snapshot('80digit-CN',dict(zip(('T','S','U','V'),[np.array([str(x) for x in row]) for row in expected]))));save();report['stage']='independent-source/carry-energy';native=[[exact(a)+exact(b) for a,b in zip(actual['high'][i],actual['low'][i])] for i in range(4)];ke=sum(exact(h[j])*(native[2][j]**2+native[3][j]**2-exact(old[2,j])**2-exact(old[3,j])**2) for j in range(len(h)))*exact(rho)*exact(area)/2;source=mp.mpf(0)
 for j in range(len(h)-1):
  du=(exact(old[2,j+1])+native[2][j+1]-exact(old[2,j])-native[2][j])/2;dv=(exact(old[3,j+1])+native[3][j+1]-exact(old[3,j])-native[3][j])/2;source+=exact(mu[j])*(du**2+dv**2)/exact(d[j])
 source*=900*exact(rho)*exact(area);source_bound=500*exact(np.finfo(float).eps)*exact(rho)*exact(area)/2*sum(exact(h[j])*(exact(old[2,j])**2+exact(old[3,j])**2+native[2][j]**2+native[3][j]**2) for j in range(len(h)));report.update(KE_change_J=float(ke),resolved_source_J=float(source),source_error_J=float(ke+source),original_source_bound_J=float(source_bound));save();check(abs(ke+source)<=source_bound,'originalresolvedKE/source500eps')
 with zipfile.ZipFile(checked(tspec['archived_sources'])) as z:text=z.read('veros/core/density/gsw.py').decode()
 check(hashlib.sha256(text.encode()).hexdigest()==historical['provenance']['source_sha256']['veros/core/density/gsw.py'],'archivedindependentEOScoefficients');G=functions(text,types.SimpleNamespace(asarray=lambda x:x,sqrt=mp.sqrt,log=mp.log,maximum=max));e_native=finite_energy(old[0],old[1],native[0],native[1],p,h,rho,area,G);report['pressure_integrals']+=len(h);e_reference=finite_energy(old[0],old[1],expected[0],expected[1],p,h,rho,area,G);report['pressure_integrals']+=len(h);report.update(native_finite_enthalpy_J=float(e_native),reference_finite_enthalpy_J=float(e_reference),carry_energy_error_J=float(e_native-e_reference));save();check(abs(e_native-e_reference)<=mp.mpf(str(SPEC['finite_enthalpy_bound_J'])),'originalfiniteenthalpycarrybound');check(report['MP_CN_solves']==4 and report['pressure_integrals']==28,'boundedindependentcalls');report.update(status='verified',stage='complete',native_residual_CN_carry_verified=True,scope='OnecompilednativeVerosTDMAfourfieldresidualCNmapatacceptedsecondhalf,alloldhigh/lowbitsretained,originalCN/inventory/resolvedKEsource/finiteenthalpycarrycriteria. No newevent/root/fullVerosteporAD. CommonpressureEOS5preparationandindependent.01Jbuoyancyworkremainrequiredbeforecoupledderivativeclaims.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_residual_CN_carry_verified','source_error_J','original_source_bound_J','carry_energy_error_J','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
