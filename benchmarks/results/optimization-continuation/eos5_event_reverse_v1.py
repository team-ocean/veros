"""Test saved-segment reverse derivatives against forward AD and finite changes."""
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
from eos5_jax_event_v2 import event_moments
from eos5_jax_event_reverse_v1 import event_moment_values, replay, capture, KEYS, MAX_SCALE
from eos5_event_float64_v2 import integrate
B=Path(__file__).resolve().parent;SP=B/'eos5-event-reverse-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-event-reverse-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],reverse_evaluations=0,fullinput_JVP_evaluations=0,ordinary_integrations=0,MP_references=0,CN_solves=0,EOS_calls=0,root_evaluations=0,native_steps=0)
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
 parent=load(SPEC['accepted_derivative']);check(parent['compiled_initial_log_energy_JVP_verified'],'accepted originalforward/finite case');compiled_parent=load(SPEC['compiled_primal']);host=arrays(compiled_parent['compiled_inputs']);source_spec=load(compiled_parent['specification']);point=arrays(source_spec['point']);baseline=arrays(parent['primal']);names=('N','Q','M','bg','fraction','ratio','energy','previous','h','eke_rate','total','ck','ce','mxl_min','mu_floor','mu_max');args=tuple(jnp.asarray(host[k],dtype=jnp.float64) for k in names);check(jax.default_backend()=='cpu' and bool(jax.config.jax_enable_x64),'CPUfloat64reverse runtime');coarse=load(source_spec['coarse_result']);base=arrays(coarse['accepted_root']);profile=arrays(coarse['selected_column']['profiles']);s=dict(load(source_spec['historical_parent'])['response_settings']);width=base['d'].astype(L).copy();width[-1]/=2;weights=L(s['rho_0'])*L(profile['area_t'])*width*L(float(host['total']*host['ratio']))*host['N'].astype(L);weight=jnp.asarray(weights,dtype=jnp.float64)
 def objective(*values):return jnp.vdot(weight,event_moment_values(*values)[3])
 report['stage']='compiling-reverse';save();started=time.perf_counter();compiled=jax.jit(jax.value_and_grad(objective,argnums=tuple(range(16)))).lower(*args).compile();report['reverse_compilation_seconds']=time.perf_counter()-started;started=time.perf_counter();value,gradient=compiled(*args);jax.block_until_ready((value,gradient));report['reverse_execution_seconds']=time.perf_counter()-started;report['reverse_evaluations']=1;gradient=tuple(np.asarray(x) for x in gradient);report['reverse']=snapshot('reverse',dict(value=np.asarray(value),**dict(zip(names,gradient))));check(all(np.isfinite(x).all() for x in gradient),'all16preparedinputgradientsfinite')
 _,residual=capture(args);raw=replay(residual[0],residual[1],residual[2],residual[3]);jax.block_until_ready(raw);replayed={k:np.asarray(v) for k,v in zip(KEYS,raw)};report['replayed']=snapshot('fixed-segment-primal',replayed);check(all(np.allclose(replayed[k],baseline[k],rtol=1e-11,atol=1e-16) for k in KEYS),'originalmomentprecisionofreverseprimal');original_tangent=arrays(parent['tangent']);energy_product=np.sum(gradient[6].astype(L)*host['energy'].astype(L));forward_product=np.sum(weights*original_tangent['mean_kh'].astype(L));oracle=arrays(parent['reference']);mp.mp.dps=80;reference=sum(mp.mpf(str(oracle['mean_kh'][j]))*mp.mpf(float(weight[j])) for j in range(len(weights)));report.update(energy_reverse_work_J=float(energy_product),energy_forward_reverse_error_J=float(energy_product-forward_product),energy_independent_work_error_J=float(mp.mpf(str(energy_product))-reference));save();check(abs(mp.mpf(str(energy_product))-reference)<=mp.mpf('.01'),'originalindependentenergyworkprecision')
 coefficients=np.asarray(SPEC['direction_coefficients']);tangents=tuple(v*c for v,c in zip(args,coefficients))
 def forward(*values):return jax.jvp(event_moments,values,tangents)
 report['stage']='compiling-fullinput-forward';save();started=time.perf_counter();forward_compiled=jax.jit(forward).lower(*args).compile();report['forward_compilation_seconds']=time.perf_counter()-started;primal,tangent=forward_compiled(*args);jax.block_until_ready((primal,tangent));report['fullinput_JVP_evaluations']=1;tangent={k:np.asarray(tangent[k]) for k in KEYS};report['tangent']=snapshot('fullinput-tangent',tangent);jvp=np.sum(weights*tangent['mean_kh'].astype(L));vjp=sum(np.sum(g.astype(L)*np.asarray(t).astype(L)) for g,t in zip(gradient,tangents));bound=L('1e-9')+L('1e-5')*max(abs(jvp),abs(vjp));report['transpose']=dict(forward_J=float(jvp),reverse_J=float(vjp),absolute_error_J=float(abs(jvp-vjp)),original_bound_J=float(bound));save();check(abs(jvp-vjp)<=bound,'originalfullinputtransposecriterion');check(abs(float(np.asarray(value))-float(np.sum(weights*baseline['mean_kh'].astype(L))))<=.01,'unchangedforwardobserver')
 cases={};report['ordinary_cases']=[];report['stage']='original-signed-finite-scales';save()
 for radius in (.001,.0003):
  for sign in (1,-1):
   alpha=sign*radius;v={k:host[k]*np.exp(alpha*c) for k,c in zip(names,coefficients)};settings=dict(s,dt_mom=float(v['total']),dt_tracer=float(v['total']*v['ratio']),c_k=float(v['ck']),c_eps=float(v['ce']),mxl_min=float(v['mxl_min']),kappaM_min=float(v['mu_floor']),kappaM_max=float(v['mu_max']));prepared=dict(n=len(weights),N=v['N'],M=v['M'],Q=v['Q'],bg=v['bg'],fraction=v['fraction'],ratio=v['ratio'],source0=v['M']*v['mu_floor']+v['eke_rate']);data=dict(energy=v['energy'],previous_source=v['previous'],h=v['h'],eke_rate=v['eke_rate']);report['ordinary_integrations']+=1;result=integrate(prepared,data,settings);cases[alpha]=result;report['ordinary_cases'].append(dict(alpha=alpha,fields=snapshot('ordinary-'+str(alpha),result)));save()
 fd=[]
 for radius in (.001,.0003):
  for key in KEYS:
   estimate=(cases[radius][key]-cases[-radius][key])/(2*radius);error=float(np.max(abs(estimate-tangent[key])));bound=1e-8+.002*float(np.max(abs(tangent[key])));fd.append(dict(radius=radius,moment=key,error=error,bound=bound,passed=error<=bound))
 report['original_finite_difference_comparisons']=fd;save();check(all(x['passed'] for x in fd),'originalfullinputtwo-radiusfinite-differencecriterion');work=lambda v:np.sum(weights*v['mean_kh'].astype(L));W0=work(baseline);floor=500*L(np.finfo(float).eps)*abs(W0);taylor=[]
 for sign in (1,-1):
  remainders=[abs(work(cases[sign*r])-W0-L(sign*r)*vjp) for r in (.001,.0003)];resolved=all(x>floor for x in remainders);order=float(np.log(remainders[0]/remainders[1])/np.log(L(.001)/L(.0003))) if resolved else None;taylor.append(dict(sign=sign,remainders_J=[float(x) for x in remainders],roundoff_floor_J=float(floor),order=order,passed=resolved and order>=1.8))
 report['original_Taylor_comparisons']=taylor;save();check(all(x['passed'] for x in taylor),'originalfullinputTaylorcriterion');check(all(np.all(gradient[i]==0) for i in (8,13,15)),'inactivegeometry/capeligibilityhaszerophysicalderivative');report.update(status='verified',stage='complete',continuous_event_reverse_interface_verified=True,scope='All16preparedinputgradientsfinite;onefixedfullinputdirectionpassesforward/reversecriterion,independentordinaryFDandTaylor;incomingenergyprojectionmatchesreused80digitreferencewithin.01J. Internalfixedeventtimesvalidbecausephysicalflowandintegrandscontinuousattransverseevents;finaltimedependenceretained. No independent80digitfullinputtangent,fullcoupledroot/EOS/carry/nativeVerostep/globalorinferenceclaim. Fixedscaledseriesuses39termsand16doublingsteps,overflowreturnsnonfiniteandmustberejected.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','continuous_event_reverse_interface_verified','energy_independent_work_error_J','transpose','original_Taylor_comparisons','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
