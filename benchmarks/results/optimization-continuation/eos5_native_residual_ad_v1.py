"""One native conditional residual direction through preparation and events."""
import os
os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import json,hashlib,time,traceback,sys,gc
import numpy as np
sys.path.insert(0,'/home/dion/Documents/Codex/2026-11-07/advance-the-differentiable-ocean-campaign-in/work/eos5-reference-deps')
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
from eos5_jax_conditional_v2 import prepare
from eos5_jax_event_v2 import event_moments
from eos5_jax_event_reverse_v1 import event_moment_values
from eos5_piecewise_column_v2 import prepare as prepare_numpy
from eos5_event_float64_v2 import integrate as integrate_numpy
from eos5_column_reference_v2 import functions
B=Path(__file__).resolve().parent;SP=B/'eos5-native-residual-ad-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-native-residual-ad-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],native_JVP_evaluations=0,native_VJP_evaluations=0,ordinary_prepared_integrations=0,root_evaluations=0,new_MP_solves_or_integrations=0,full_native_steps=0)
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
 accepted=load(SPEC['native_primal']);check(accepted['native_composed_conditional_verified'],'acceptednativecomposedprimal');host=arrays(accepted['inputs']);names=tuple(host);args=tuple(jnp.asarray(host[k]) for k in names);n=len(host['mu']);q0=jnp.zeros(2*n-1,dtype=jnp.float64);direction=np.cos(.37+.43*np.arange(2*n-1));direction/=np.max(abs(direction));cotangent=np.sin(.19+.71*np.arange(2*n-1));cotangent/=np.linalg.norm(cotangent);seed=jnp.asarray(direction);v=jnp.asarray(cotangent);baseline_event=arrays(accepted['fields']['event']);baseline_prepared=arrays(accepted['fields']['prepared']);cspec=load(accepted['specification']);cn_parent=load(cspec['native_CN']);cnspec=load(cn_parent['specification']);temporal=load(cnspec['temporal_result']);tspec=load(temporal['specification']);historical=load(tspec['historical_parent']);settings=dict(historical['response_settings'],dt_mom=900.,dt_tracer=43200.);coarse=load(tspec['coarse_result']);profile=arrays(coarse['selected_column']['profiles']);weights=L(settings['rho_0'])*L(profile['area_t'])*host['width'].astype(L)*L(43200);W0=np.sum(weights*baseline_prepared['N'].astype(L)*baseline_event['mean_kh'].astype(L));weight=jnp.asarray(weights,dtype=jnp.float64);Wscale=jnp.asarray(float(W0));report['direction']=snapshot('direction',dict(q=np.asarray(q0),direction=direction,cotangent=cotangent,work_weights=np.asarray(weight),work_scale=np.asarray(Wscale)));check(jax.default_backend()=='cpu' and bool(jax.config.jax_enable_x64),'nativeCPUfloat64runtime')
 def varied(q):
  values=list(args);values[2]=args[2]*jnp.exp(q[:n]);values[3]=jnp.concatenate((args[3][:-1]*jnp.exp(q[n:]),jnp.zeros(1,dtype=q.dtype)));return tuple(values)
 def forward(q):
  values=varied(q);cn,z,e_args=prepare(*values);event=event_moments(*e_args);residual=jnp.concatenate((jnp.log(event['mean_mu']/values[2]),jnp.log(event['mean_kh'][:-1]/values[3][:-1])));work=jnp.vdot(weight,z['N']*event['mean_kh']);out={k:event[k] for k in ('end','mean','mean_mu','mean_kh','heat')};out.update(residual=residual,work=work,phi=jnp.vdot(v,residual)+work/Wscale,cn_delta=cn['delta'],cn_high=cn['high'],cn_low=cn['low'],N=z['N'],Nold=z['Nold'],Nnew=z['Nnew'],M=z['M'],Q=z['Q'],fraction=z['fraction'],source0=z['source0']);return out
 def forward_product(q):return jax.jvp(forward,(q,),(seed,))
 report['stage']='compiling-native-prepared-JVP';save();started=time.perf_counter();compiled_forward=jax.jit(forward_product).lower(q0).compile();report['JVP_compilation_seconds']=time.perf_counter()-started;started=time.perf_counter();primal,tangent=compiled_forward(q0);jax.block_until_ready((primal,tangent));report['JVP_execution_seconds']=time.perf_counter()-started;report['native_JVP_evaluations']=1;primal={k:np.asarray(x) for k,x in primal.items()};tangent={k:np.asarray(x) for k,x in tangent.items()};report.update(primal=snapshot('native-JVP-primal',primal),tangent=snapshot('native-JVP-tangent',tangent));check(all(np.isfinite(x).all() for x in tangent.values()),'finitenativepreparedtangent');check(all(np.allclose(primal[k],baseline_event[k],rtol=1e-11,atol=1e-16) for k in ('end','mean','mean_mu','mean_kh','heat')) and np.max(abs(primal['residual']))<=1e-13,'unchangedacceptednativeprimalafterAD');del compiled_forward;jax.clear_caches();gc.collect()
 def objective(q):
  values=varied(q);cn,z,e_args=prepare(*values);end,mean,mean_mu,mean_kh,heat=event_moment_values(*e_args);residual=jnp.concatenate((jnp.log(mean_mu/values[2]),jnp.log(mean_kh[:-1]/values[3][:-1])));work=jnp.vdot(weight,z['N']*mean_kh);return jnp.vdot(v,residual)+work/Wscale
 report['stage']='compiling-native-prepared-VJP';save();started=time.perf_counter();compiled_reverse=jax.jit(jax.value_and_grad(objective)).lower(q0).compile();report['VJP_compilation_seconds']=time.perf_counter()-started;started=time.perf_counter();value,gradient=compiled_reverse(q0);jax.block_until_ready((value,gradient));report['VJP_execution_seconds']=time.perf_counter()-started;report['native_VJP_evaluations']=1;value,gradient=np.asarray(value),np.asarray(gradient);report['reverse']=snapshot('native-VJP',dict(value=value,gradient=gradient));check(np.isfinite(gradient).all() and abs(float(value)-float(primal['phi']))<=1e-12,'finiteconsistentnativepreparedreverse');reverse=L(gradient.astype(L)@direction.astype(L));forward_value=L(tangent['phi']);bound=L('1e-9')+L('1e-5')*max(abs(reverse),abs(forward_value));report['transpose']=dict(forward=float(forward_value),reverse=float(reverse),error=float(abs(reverse-forward_value)),bound=float(bound));save();check(abs(reverse-forward_value)<=bound,'originalnativepreparedtransposecriterion')
 C=functions(checked(tspec['stable_density_source']).read_text(),np)
 for name in list(C):
  if name=='rho0' or (name.startswith('v') and name[1:].isdigit()):C[name]=L(C[name])
 def stability(T,S):
  result=-L(settings['grav'])/L(settings['rho_0'])*(C['gsw_rho'](S[1:],T[1:],host['pressure'][:-1].astype(L))-C['gsw_rho'](S[:-1],T[:-1],host['pressure'][:-1].astype(L)))/host['d'][:-1].astype(L);return np.r_[result,result[-1]].astype(float)
 old=host['high'].astype(L)+host['low'].astype(L);data=dict(zip(('T','S','U','V'),old));data.update(h=host['h'],d=host['d'],bg=host['bg'],width=host['width'].astype(L),N0=stability(old[0],old[1]),energy=host['energy'],previous_source=host['previous'],eke_rate=host['eke_rate'],stability=stability);cases={};report['ordinary_cases']=[];report['stage']='independentordinarysignedscales';save()
 for radius in (.001,.0003):
  for sign in (1,-1):
   alpha=sign*radius;q=alpha*direction;mu=host['mu']*np.exp(q[:n]);kh=np.r_[host['kh'][:-1]*np.exp(q[n:]),0.];z=prepare_numpy(data,mu,kh,settings);report['ordinary_prepared_integrations']+=1;event=integrate_numpy(z,data,settings);residual=np.r_[np.log(event['mean_mu']/mu),np.log(event['mean_kh'][:-1]/kh[:-1])];work=np.sum(weights*z['N'].astype(L)*event['mean_kh'].astype(L));phi=np.sum(cotangent.astype(L)*residual.astype(L))+work/L(float(W0));case={k:event[k] for k in ('end','mean','mean_mu','mean_kh','heat')};case.update(residual=residual,work=np.asarray(work),phi=np.asarray(phi),N=z['N'],M=z['M'],Q=z['Q'],fraction=np.asarray(z['fraction']));cases[alpha]=case;report['ordinary_cases'].append(dict(alpha=alpha,fields=snapshot('ordinary-'+str(alpha),case)));save()
 comparisons=[]
 for radius in (.001,.0003):
  for key in ('residual','end','mean','mean_mu','mean_kh','heat','phi'):
   estimate=(cases[radius][key]-cases[-radius][key])/(2*radius);error=float(np.max(abs(estimate-tangent[key])));limit=1e-8+.002*float(np.max(abs(tangent[key])));comparisons.append(dict(radius=radius,field=key,error=error,bound=limit,passed=error<=limit))
 report['original_finite_difference_comparisons']=comparisons;save();check(all(x['passed'] for x in comparisons),'originalindependentnativepreparedfinite-differencecriterion');floor=500*L(np.finfo(float).eps)*abs(L(primal['phi']));taylor=[]
 for sign in (1,-1):
  errors=[abs(L(cases[sign*r]['phi'])-L(primal['phi'])-L(sign*r)*reverse) for r in (.001,.0003)];resolved=all(x>floor for x in errors);order=float(np.log(errors[0]/errors[1])/np.log(L(.001)/L(.0003))) if resolved else None;taylor.append(dict(sign=sign,remainders=[float(x) for x in errors],roundoff_floor=float(floor),order=order,passed=resolved and order>=1.8))
 report['original_Taylor_comparisons']=taylor;save();check(all(x['passed'] for x in taylor),'originalnativepreparedTaylorcriterion');check(report['native_JVP_evaluations']==1 and report['native_VJP_evaluations']==1 and report['ordinary_prepared_integrations']==4,'boundednativepreparedADandordinarycalls');report.update(status='verified',stage='complete',native_prepared_residual_AD_direction_verified=True,scope='One27dimensionalmean-log-coefficientdirectionthroughnativeCN/EOS/M/Q/fundingandnativeevents,onefullreversecontraction,originalindependentNumPy-longdoubleordinaryFD/Taylorcriteria. Fourordinarypointsareconditionalmeanmaps,notselfconsistentphysicalrootupdates. No newroot,independent80digitcoupledvariationalreference,implicitcontrol/fullVerosstep/globalorinferenceclaim. CapturedCN/preparationtangentspermitnextindependentvariationwithoutrepeatingAD.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_prepared_residual_AD_direction_verified','transpose','original_Taylor_comparisons','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
