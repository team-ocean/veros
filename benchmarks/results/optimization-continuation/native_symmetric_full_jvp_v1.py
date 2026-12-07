"""Complete native capped circulation tangent against an independent reference."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import ast,copy,hashlib,json,time,traceback,zipfile
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from native_midpoint_background_contribution_probe_v3 import install
from native_capped_full_simulation_v4 import simulation
from veros.core import utilities
B=Path(__file__).resolve().parent;SP=B/'native-symmetric-full-jvp-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-symmetric-full-jvp-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],native_evaluations=0,AD_calls=0,control_AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.))
def ref(p):p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name

def arrays(label,values):
 p=OUT/(label+'.npz');assert not p.exists();np.savez_compressed(p,**{n:np.asarray(v) for n,v in values.items()});return ref(p)
def floating(carry):
 values={n:v for n,v in carry.variables.items() if np.issubdtype(v.dtype,np.floating)}
 for name,fields in carry.diagnostics.items():values.update({'diagnostic_'+name+'_'+n:v for n,v in fields.items() if np.issubdtype(v.dtype,np.floating)})
 return values
report.update(producer=ref(__file__),specification=ref(SP));save()
try:
 checked(SPEC['producer']);baseline=json.loads(checked(SPEC['native_primal']).read_text());validation=json.loads(checked(SPEC['native_verification']).read_text());check(baseline['status']=='measured' and validation['complete_native_capped_primal_verified'],'complete native physical prerequisite');primary=json.loads(checked(baseline['specification']).read_text());source=json.loads(checked(primary['source_specification']).read_text());original=json.loads(checked(source['native_configuration']).read_text());a=read(original['cases'][0]['initial']);base=read(source['unperturbed_initial']);s=baseline['settings']
 for item in SPEC['sources']:checked(item)
 for item,names in [(source['fixture_helper'],{'fixture','stratification'}),(primary['carry_helper'],{'snapshot','restore'})]:
  p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 data=fixture(a,base,64,1.,s);initial=dict(temp=data['temp'],salt=data['salt'],u=data['u'],w=data['w'],tke=data['energy'],bank=data['bank'],forcing=data['forcing']);policy=install();model=simulation(initial=initial,dt_seconds=s['dt_mom']);
 with model.state.settings.unlock():model.state.settings.AB_eps=s['AB_eps']
 prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);report.update(settings=dict(model.state.settings.items()),carry_schema=baseline['carry_schema'],policy={n:v for n,v in policy.items() if not callable(v)},provenance=collect(dict(setup='native_capped_full_jvp_v1',device='cpu'),source_directory=OUT/'sources'));check(report['settings']==s,'unchanged complete native physical settings')
 for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==baseline['provenance'][name],'same runtime '+name)
 current=restore(baseline['initial'],prepared.pack(model.state),report['carry_schema']);reference_endpoint=read(baseline['endpoint']);mode_u=data['u_mode'];mode_w=np.cumsum(-data['h']*(mode_u-np.roll(mode_u,1,axis=0))/data['dx'],axis=-1);du=jnp.zeros_like(current.variables.u).at[2:-2,2:-2].set(jnp.broadcast_to(jnp.asarray(mode_u)[:,None,:,None],current.variables.u[2:-2,2:-2].shape));dw=jnp.zeros_like(current.variables.w).at[2:-2,2:-2].set(jnp.broadcast_to(jnp.asarray(mode_w)[:,None,:,None],current.variables.w[2:-2,2:-2].shape));du=utilities.enforce_boundaries(du,True);dw=utilities.enforce_boundaries(dw,True)
 def controlled(control):return prepared.replace_variables(current,u=current.variables.u+(control-1.)*du,w=current.variables.w+(control-1.)*dw)
 before,seed=jax.jvp(controlled,(jnp.asarray(1.),),(jnp.asarray(1.),));report['control_AD_calls']=1;report['initial_tangent']=arrays('initial-tangent',floating(seed));report['initial'],schema=snapshot(OUT/'initial.npz',before);check(schema==report['carry_schema'],'complete input schema');actual=read(report['initial']);old=read(baseline['initial']);check(actual.keys()==old.keys() and all(np.array_equal(actual[n],old[n]) for n in old),'exact176field original input');check(all(np.array_equal(np.asarray(seed.variables.u[2:-2,j]),np.asarray(seed.variables.u[2:-2,2])) and np.array_equal(np.asarray(seed.variables.w[2:-2,j]),np.asarray(seed.variables.w[2:-2,2])) for j in (2,3)),'same smooth circulation derivative on both rows')
 report.update(stage='complete-native-JVP',native_evaluations=1,AD_calls=1);save();candidate,tangent=jax.jvp(lambda carry:prepared.step(carry)[0],(before,),(seed,));jax.block_until_ready((candidate,tangent));report['primal'],schema=snapshot(OUT/'primal.npz',candidate);report['carry_tangent']=arrays('carry-tangent',floating(tangent));check(schema==report['carry_schema'],'complete output schema');prepared.check_status(candidate);value=read(report['primal']);fields=read(report['carry_tangent']);expected_float={n:v for n,v in reference_endpoint.items() if np.issubdtype(v.dtype,np.floating)};check(fields.keys()==expected_float.keys(),'complete floating native tangent fields');report['nonfinite']={n:int(np.sum(~np.isfinite(v))) for n,v in fields.items() if not np.isfinite(v).all()};report['primal_bitwise_parity']={n:bool(np.array_equal(value[n],reference_endpoint[n])) for n in value};save();check(not report['nonfinite'],'finite complete native tangent');moment_fields={'tke','tke_diss','research_capped_mean_energy','research_capped_mean_kappa','research_capped_mean_heat'}
 for name,actual in value.items():
  if name=='research_capped_trace':
   original=reference_endpoint[name];active=actual[:,1]>0;report['strict_error_trace_parity_passed']=bool(np.allclose(actual,original,rtol=1e-12,atol=1e-11));report['error_trace_maximum_difference']=float(np.max(abs(actual[:,2]-original[:,2])));save();check(all(np.array_equal(actual[:,i],original[:,i]) for i in (0,1,3,4,5)),'exact native adaptive times/sizes/decisions/minima/status');check(np.isfinite(actual).all() and np.all(actual[active,2]>=0) and np.max(actual[active,2])<.9**8,'original native acceptance and maximum-step branch');continue
  rtol,atol=(1e-11,1e-16) if name in moment_fields else (SPEC['physical_criteria']['native_equation_rtol'],SPEC['physical_criteria']['native_equation_atol']);check(np.allclose(actual,reference_endpoint[name],rtol=rtol,atol=atol),'original native physical primal parity '+name)
 r=(slice(2,-2),slice(2,-2));t=int(value['tau'])
 # The new tracer map is polynomial transport plus a linear CN solve at the supplied coefficient tangent.
 # Complex arithmetic checks this chain independently of JAX; complete control FD remains separate.
 from symmetric_saved_reference_v1 import half
 p=checked(SPEC['cn_helper']);node=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='cn');exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),globals())
 complex_step=1e-20;ca={n:v.astype(complex) if np.issubdtype(v.dtype,np.floating) else v.copy() for n,v in old.items()};ca['u']+=1j*complex_step*np.asarray(du);ca['w']+=1j*complex_step*np.asarray(dw);ti=int(old['tau']);pre,_=half(ca,s,ca['temp'][...,ti],ca['salt'][...,ti]);ck=value['kappaM'][r].astype(complex)+1j*complex_step*fields['kappaM'][r];total=ck+np.r_[np.full(3,2e-5),0.];mixed={n:pre[n].copy() for n in ('temp','salt')};mixed['temp'][r]=cn(pre['temp'][r],total,old['dzt'],old['dzw'],s['dt_mom'],old['forc_temp_surface'][r]);offset=pre['salt'][r][...,:1];mixed['salt'][r]=cn(pre['salt'][r]-offset,total,old['dzt'],old['dzw'],s['dt_mom'],old['forc_salt_surface'][r])+offset
 for n in mixed:mixed[n][:2]=mixed[n][-4:-2];mixed[n][-2:]=mixed[n][2:4]
 final_ref,_=half(ca,s,mixed['temp'],mixed['salt']);groups={}
 for stage,expected in [('premix',pre),('postmix',mixed),('endpoint',final_ref)]:
  for n in ('temp','salt'):
   field=('research_capped_'+stage+'_'+n) if stage!='endpoint' else n;actual=fields[field][r];actual=actual[...,t] if stage=='endpoint' else actual;direction=expected[n][r].imag/complex_step;bound=SPEC['criteria']['FD_absolute']+SPEC['criteria']['FD_relative']*np.linalg.norm(direction);ratio=float(np.linalg.norm(actual-direction)/bound);groups[stage+'_'+n]=ratio;report['independent_tracer_chain_error_to_tolerance']=groups;save();check(ratio<=1,'independent complex tracer direction '+stage+' '+n)
 dt=L(s['dt_mom']);rho=L(s['rho_0']);volume=actual_volume=value['area_t'][r][...,None].astype(L)*np.asarray(data['width'],dtype=L);k=value['kappaM'][r].astype(L);dk=fields['kappaM'][r].astype(L);n=value['research_capped_nmid'][r].astype(L).copy();dn=fields['research_capped_nmid'][r].astype(L).copy();n[...,-1]=0;dn[...,-1]=0;work_derivative=rho*dt*np.sum((dk*n+k*dn)*volume);report['physical_work_derivative_J']=float(work_derivative);save()
 target=fields['research_capped_mean_kappa'][r];linear_residual=float(np.max(abs(dk-target))/max(1e-30,np.max(abs(dk))));report['implicit_tangent_residual']=linear_residual;save();check(linear_residual<=SPEC['linear_relative_tolerance'],'actual native implicit tangent residual');q=value['research_capped_transport'].astype(L);dq=fields['research_capped_transport'].astype(L);mean=value['research_capped_mean_energy'][r].astype(L);dmean=fields['research_capped_mean_energy'][r].astype(L);flow=(dt*(q@dmean.ravel()+dq@mean.ravel())).reshape(k.shape);terms=[rho*dt*np.sum(fields['K_diss_v'][r].astype(L)*volume),rho*np.sum(flow*volume),-rho*np.sum(fields['tke'][r][...,t].astype(L)*volume),-work_derivative,-rho*dt*np.sum(fields['research_capped_mean_heat'][r].astype(L)*volume)];closure=sum(terms);bound=500*L(np.finfo(float).eps)*(sum(abs(v) for v in terms)+1);report.update(directional_energy_residual_J=float(closure),directional_energy_bound_J=float(bound));save();check(abs(closure)<=bound,'original differentiated physical source/transport/work/heat balance');check(value['research_capped_RK_status']==0 and value['research_capped_root_residual']<=1e-13 and value['research_capped_minimum_stage_energy']>=0,'original primal root/RK/positivity status')
 check(report['native_evaluations']==1 and report['AD_calls']==1,'frozen one native derivative request');report.update(status='measured',stage='complete',symmetric_native_JVP_staged_checks_verified=True,scope='One original circulation direction through the separate complete symmetric native interval. Complete176-field primal and164floating tangents captured; finite physical products, primal parity, independent complex tracer stages, actual implicit tangent residual and differentiated energy identity verified. Complete control FD, physical-work finite prediction/Taylor and full-input reverse/replay remain required; prior map derivatives do not transfer. Normalized RK error diagnostic precision remains unsupported. No new detachment, controller/tolerance change or physical adoption.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_evaluations','AD_calls','symmetric_native_JVP_staged_checks_verified','physical_work_derivative_J','implicit_tangent_residual','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
