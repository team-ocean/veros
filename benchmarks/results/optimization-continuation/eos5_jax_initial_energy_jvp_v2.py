"""Compiled event JVP versus independent variation and original finite scales."""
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
from eos5_event_float64_v2 import integrate
B=Path(__file__).resolve().parent;SP=B/'eos5-jax-initial-energy-jvp-v2-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'eos5-jax-initial-energy-jvp-v2-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],JAX_JVP_evaluations=0,ordinary_integrations=0,MP_variational_references=0,CN_solves=0,EOS_calls=0,root_evaluations=0,native_steps=0)
def ref(p):p=Path(p);return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def arrays(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
def snapshot(label,values):p=OUT/(label+'.npz');np.savez_compressed(p,**values);return ref(p)
try:
 checked(SPEC['producer'])
 for x in SPEC['sources']:checked(x)
 parent=load(SPEC['compiled_primal']);check(parent['jax_native_history_event_primal_verified'],'acceptedcompiledCPUprimal');source_spec=load(parent['specification']);point=arrays(source_spec['point']);baseline=arrays(parent['fields']);host_args=arrays(parent['compiled_inputs']);names=('N','Q','M','bg','fraction','ratio','energy','previous','h','eke_rate','total','ck','ce','mxl_min','mu_floor','mu_max');args=tuple(jnp.asarray(host_args[k],dtype=jnp.float64) for k in names);check(jax.default_backend()=='cpu' and bool(jax.config.jax_enable_x64),'CPUfloat64tangent runtime')
 def component_jvp(*values):
  tangents=tuple(value if i==6 else jnp.zeros_like(value) for i,value in enumerate(values));return jax.jvp(event_moments,values,tangents)
 report['stage']='compiling-forward-tangent';save();started=time.perf_counter();compiled=jax.jit(component_jvp).lower(*args).compile();report['compilation_seconds']=time.perf_counter()-started;started=time.perf_counter();primal,tangent=compiled(*args);jax.block_until_ready((primal,tangent));report['execution_seconds']=time.perf_counter()-started;report['JAX_JVP_evaluations']=1;primal={k:np.asarray(v) for k,v in primal.items()};keys=('end','mean','mean_mu','mean_kh','heat');tangent={k:np.asarray(tangent[k]) for k in keys};report['primal']=snapshot('compiled-jvp-primal',primal);report['tangent']=snapshot('compiled-tangent',tangent);check(int(primal['status'])==0 and all(np.isfinite(v).all() for v in tangent.values()),'validfinitecompiledforwardtangent');check(all(np.allclose(primal[k],baseline[k],rtol=1e-11,atol=1e-16) for k in keys),'originalprimalmomentcompatibility');count=int(primal['segment_count']);check(count==int(point['segment_count']) and np.array_equal(primal['segment_event_threshold'][:count]>0,point['segment_event_threshold']>0),'sameverifiednativeeventsequence');report['stage']='independent-variational-reference';save();mp.mp.dps=80;previous_result=load(SPEC['previous_derivative']);expected=arrays(previous_result['reference']);diagnostics={k:previous_result[k] for k in ('maximum_relative_event_continuity_gap','minimum_normalized_event_transversality')};report['reference']=previous_result['reference'];report['reference_reused']=True;report.update(diagnostics);save();check(diagnostics['maximum_relative_event_continuity_gap']<=1e-13 and diagnostics['minimum_normalized_event_transversality']>0,'continuousphysicalflow/integrandsattransverseevents');comparisons=[]
 for key in keys:
  true=[mp.mpf(str(x)) for x in expected[key]];err=[abs(mp.mpf(float(tangent[key][j]))-true[j]) for j in range(len(true))];tol=[mp.mpf('1e-16')+mp.mpf('1e-11')*abs(x) for x in true];comparisons.append(dict(moment=key,passed=all(x<=y for x,y in zip(err,tol)),maximum_absolute_error=float(max(err)),maximum_original_tolerance_fraction=float(max(x/y for x,y in zip(err,tol)))))
 report['independent_tangent_moment_comparisons']=comparisons;save();check(all(x['passed'] for x in comparisons),'originalmomentaccuracyforindependentJVP');coarse=load(source_spec['coarse_result']);base=arrays(coarse['accepted_root']);profile=arrays(coarse['selected_column']['profiles']);settings=load(source_spec['historical_parent'])['response_settings'];settings.update(dt_mom=float(host_args['total']),dt_tracer=float(host_args['total']*host_args['ratio']));width=base['d'].astype(L).copy();width[-1]/=2;weight=L(settings['rho_0'])*L(profile['area_t'])*width;work_weights=L(settings['dt_tracer'])*host_args['N'].astype(L)*weight;work=lambda x:np.sum(x['mean_kh'].astype(L)*work_weights);jvp_work=work(tangent);workref=sum(mp.mpf(str(expected['mean_kh'][j]))*mp.mpf(str(work_weights[j])) for j in range(len(width)));report.update(work_tangent_J=float(jvp_work),work_tangent_reference_error_J=float(mp.mpf(str(jvp_work))-workref));save();check(abs(mp.mpf(str(jvp_work))-workref)<=mp.mpf('.01'),'originalindependentpointworkprecisionfortangent');npbase=load(SPEC['float64_primal']);npbase_fields=arrays(npbase['fields']);prepared=dict(n=len(width),N=host_args['N'],N1=point['Nnew'].astype(float),M=host_args['M'],Q=host_args['Q'],bg=host_args['bg'],fraction=host_args['fraction'],ratio=host_args['ratio'],source0=point['source0'].astype(float));data=dict(energy=host_args['energy'].copy(),previous_source=host_args['previous'],h=host_args['h'],width=np.asarray(width,dtype=float),eke_rate=host_args['eke_rate']);cases={};report['ordinary_cases']=[];report['stage']='original-signed-finite-scales';save()
 report['stage']='compiling-interval-primal';save();started=time.perf_counter();primal_compiled=jax.jit(event_moments).lower(*args).compile();report['primal_compilation_seconds']=time.perf_counter()-started;report['JAX_primal_evaluations']=0;report['ordinary_reused']=0
 for radius in (.001,.0003):
  for sign in (1,-1):
   alpha=sign*radius;test_data=dict(data,energy=np.exp(alpha)*data['energy'])
   if alpha==.001:
    fields=previous_result['ordinary_cases'][0]['fields'];v=arrays(fields);report['ordinary_reused']+=1
   elif alpha==-.001:
    repaired=load(SPEC['interval_result']);fields=repaired['fields'];v=arrays(fields);report['ordinary_reused']+=1
   else:
    report['ordinary_integrations']+=1;v=integrate(prepared,test_data,settings);fields=snapshot('ordinary-'+str(alpha),v)
   finite_args=list(args);finite_args[6]=jnp.asarray(test_data['energy']);native=primal_compiled(*finite_args);jax.block_until_ready(native);native={k:np.asarray(x) for k,x in native.items()};report['JAX_primal_evaluations']+=1;native_ref=snapshot('compiled-ordinary-'+str(alpha),native);cases[alpha]=v;report['ordinary_cases'].append(dict(alpha=alpha,fields=fields,compiled_fields=native_ref));save();check(int(native['status'])==0 and bool(native['continuous_branch_certified']),'compiled original finite branch '+str(alpha));check(all(np.allclose(native[k],v[k],rtol=1e-11,atol=1e-16) for k in keys),'compiled original finite moments '+str(alpha))
 fd=[]
 for radius in (.001,.0003):
  for key in keys:
   estimate=(cases[radius][key]-cases[-radius][key])/(2*radius);error=float(np.max(abs(estimate-tangent[key])));bound=1e-8+.002*float(np.max(abs(tangent[key])));fd.append(dict(radius=radius,moment=key,error=error,bound=bound,passed=error<=bound))
 report['original_finite_difference_comparisons']=fd;save();check(all(x['passed'] for x in fd),'originaltwo-radiusfinite-differencegate');W0=work(npbase_fields);floor=500*L(np.finfo(float).eps)*abs(W0);taylor=[]
 for sign in (1,-1):
  remainders=[abs(work(cases[sign*r])-W0-L(sign*r)*jvp_work) for r in (.001,.0003)];resolved=all(x>floor for x in remainders);order=float(np.log(remainders[0]/remainders[1])/np.log(L(.001)/L(.0003))) if resolved else None;taylor.append(dict(sign=sign,remainders_J=[float(x) for x in remainders],roundoff_floor_J=float(floor),resolved=resolved,order=order,passed=resolved and order>=1.8))
 report['original_Taylor_comparisons']=taylor;save();check(all(x['passed'] for x in taylor),'originalTaylorordergate');report.update(status='verified',stage='complete',compiled_initial_log_energy_JVP_verified=True,scope='One compiledCPUJAXconditionaleventcomponent derivative for incominglogenergy;allpreparedcoefficients/history/sourceheldfixed. Independent80digitcontinuous-eventvariationalreference,originalFDscales/Taylor/moment/pointwork criteria. No coupledroot/control/usefulphysicalupdate,fullinputVJP,nativeVerostimestep,global orinferenceclaim. Event-timefirstvariation cancelsbecause physicalflowandobservedintegrandsarecontinuous atcheckedtransverseevents.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','compiled_initial_log_energy_JVP_verified','work_tangent_reference_error_J','original_Taylor_comparisons','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
