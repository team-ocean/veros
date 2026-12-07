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
from native_midpoint_background_contribution_probe_v4 import install
from native_capped_full_simulation_v4 import simulation
from veros.core import utilities
B=Path(__file__).resolve().parent;SP=B/'native-symmetric-cumulative-jvp-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-symmetric-cumulative-jvp-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],native_evaluations=0,AD_calls=0,control_AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.))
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
 checked(SPEC['producer'])
 for item in SPEC['sources']:checked(item)
 baseline=json.loads(checked(SPEC['native_primal']).read_text());primary=json.loads(checked(baseline['specification']).read_text());source=json.loads(checked(primary['source_specification']).read_text());origin=json.loads(checked(source['native_configuration']).read_text());a=read(origin['cases'][0]['initial']);base=read(source['unperturbed_initial']);s=dict(baseline['settings'],AB_eps=.1);cached=json.loads(checked(SPEC['cached_first_JVP']).read_text());prefix_verification=json.loads(checked(SPEC['cached_first_verification']).read_text());finite=json.loads(checked(SPEC['cached_first_finite']).read_text());trajectory=json.loads(checked(SPEC['trajectory_verification']).read_text());check(prefix_verification['symmetric_native_JVP_staged_checks_verified'] and finite['native_circulation_finite_prediction_verified'] and trajectory['coherent_three_interval_physical_trajectory_verified'],'validated first tangent and complete physical trajectory prerequisites')
 for item,names in [(source['fixture_helper'],{'fixture','stratification'}),(primary['carry_helper'],{'snapshot','restore'}),(SPEC['cn_helper'],{'cn'})]:
  p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 data=fixture(a,base,64,1.,s);initial=dict(temp=data['temp'],salt=data['salt'],u=data['u'],w=data['w'],tke=data['energy'],bank=data['bank'],forcing=data['forcing']);policy=install();model=simulation(initial=initial,dt_seconds=s['dt_mom']);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);report.update(settings=dict(model.state.settings.items()),carry_schema=baseline['carry_schema'],policy={n:v for n,v in policy.items() if not callable(v)},provenance=collect(dict(setup='native_symmetric_cumulative_jvp_v1',device='cpu'),source_directory=OUT/'sources'),cases=[]);check(report['settings']==s,'unchanged post-startup physical settings')
 for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==baseline['provenance'][name],'same runtime '+name)
 current=restore(cached['primal'],prepared.pack(model.state),report['carry_schema']);saved_seed=read(cached['carry_tangent']);check(len(saved_seed)==164 and all(np.isfinite(v).all() for v in saved_seed.values()),'complete finite cached first tangent')
 def controlled(delta):
  variables={name:value+delta*jnp.asarray(saved_seed[name]) for name,value in current.variables.items() if np.issubdtype(value.dtype,np.floating)}
  candidate=prepared.replace_variables(current,**variables);diagnostics={}
  for name,values in current.diagnostics.items():
   changed=copy.copy(values)
   with changed.unlock():changed.update({field:value+delta*jnp.asarray(saved_seed['diagnostic_'+name+'_'+field]) for field,value in values.items() if np.issubdtype(value.dtype,np.floating)})
   diagnostics[name]=changed
  return candidate._replace(diagnostics=diagnostics)
 before,seed=jax.jvp(controlled,(jnp.asarray(0.),),(jnp.asarray(1.),));report['control_AD_calls']=1;report['transferred_initial'],schema=snapshot(OUT/'transferred-initial.npz',before);report['transferred_seed']=arrays('transferred-seed',floating(seed));transfer=read(report['transferred_initial']);old=read(cached['primal']);seed_values=read(report['transferred_seed']);check(schema==report['carry_schema'] and transfer.keys()==old.keys() and all(np.array_equal(transfer[n],old[n]) for n in old),'exact176-field cached primal template transfer');check(seed_values.keys()==saved_seed.keys() and all(np.array_equal(seed_values[n],saved_seed[n]) for n in saved_seed),'all164floating tangent values preserved in template transfer');check(all(v.dtype==jax.dtypes.float0 for v in jax.tree.leaves(seed) if not np.issubdtype(v.dtype,np.floating)),'all integer and status tangents zero');current=before;gradient=L(prefix_verification['physical_work_derivative_J']);report['prefix_work_derivative_J']=float(gradient)
 from symmetric_tangent_checks_v1 import verify_stage
 for interval in (2,3):
  label='interval-'+str(interval);entry=dict(interval=interval);report['cases'].append(entry);entry['initial'],schema=snapshot(OUT/(label+'-initial.npz'),current);entry['incoming_tangent']=arrays(label+'-incoming-tangent',floating(seed));prepared.install(current,model.state);report.update(stage='native-JVP-'+label,native_evaluations=report['native_evaluations']+1,AD_calls=report['AD_calls']+1);save();check(report['native_evaluations']<=2 and report['AD_calls']<=2,'two additional JVP calls maximum');candidate,tangent=jax.jvp(lambda carry:prepared.step(carry)[0],(current,),(seed,));jax.block_until_ready((candidate,tangent));entry['primal'],schema=snapshot(OUT/(label+'-primal.npz'),candidate);entry['carry_tangent']=arrays(label+'-tangent',floating(tangent));save();check(schema==report['carry_schema'],'complete native output schema');prepared.check_status(candidate);incoming=read(entry['initial']);dincoming=read(entry['incoming_tangent']);value=read(entry['primal']);fields=read(entry['carry_tangent']);target_raw=json.loads(checked(trajectory['cases'][interval-1]['native']).read_text());target=read(target_raw['endpoint']);entry['nonfinite']={name:int(np.sum(~np.isfinite(v))) for name,v in fields.items() if not np.isfinite(v).all()};entry['primal_bitwise_parity']={name:bool(np.array_equal(value[name],target[name])) for name in value};save();check(len(value)==176 and len(fields)==164 and not entry['nonfinite'],'complete finite native tangent');check(all(np.isfinite(v).all() for v in value.values()),'finite full native primal')
  for name,actual in value.items():
   if name=='research_capped_trace':
    original=target[name];active=actual[:,1]>0;entry['strict_error_trace_parity_passed']=bool(np.allclose(actual,original,rtol=1e-12,atol=1e-11));entry['error_trace_maximum_difference']=float(np.max(abs(actual[:,2]-original[:,2])));save();check(all(np.array_equal(actual[:,i],original[:,i]) for i in (0,1,3,5)),'exact adaptive time/step/acceptance/status path');check(np.allclose(actual[:,4],original[:,4],rtol=1e-11,atol=1e-16) and np.all(actual[:,4]>=0),'original moment accuracy for evolved minimum-energy values');check(np.isfinite(actual).all() and np.all(actual[active,2]>=0) and np.max(actual[active,2])<.9**8,'original acceptance and maximum-step branch');continue
   moment=name in ('tke','tke_diss','research_capped_mean_energy','research_capped_mean_kappa','research_capped_mean_heat','research_capped_minimum_stage_energy');rtol,atol=(1e-11,1e-16) if moment else (1e-12,1e-11);check(np.allclose(actual,target[name],rtol=rtol,atol=atol),'original physical primal parity '+name)
  tt=int(value['tau']);check(np.all(value['tke'][2:-2,2:-2,:,tt]>=0) and np.all(value['research_background_energy']>=0),'original strict physical store positivity');check(value['research_capped_root_residual']<=1e-13 and value['research_capped_RK_status']==0,'original primal root and RK status');r=(slice(2,-2),slice(2,-2));width=value['dzw'].astype(L).copy();width[-1]/=2;work=L(s['rho_0'])*L(s['dt_mom'])*np.sum(value['kappaM'][r][...,:3].astype(L)*value['research_capped_nmid'][r][...,:3].astype(L)*value['area_t'][r][...,None].astype(L)*width[:3]);entry['physical_primal_work_J']=float(work);check(abs(work-L(trajectory['cases'][interval-1]['mixing_work_J']))<=L('.01'),'original primal point-work .01J consistency');save();entry['stage_checks']=verify_stage(incoming,dincoming,value,fields,s,cn,SPEC['criteria']);gradient+=L(entry['stage_checks']['physical_work_derivative_J']);report['cumulative_work_derivative_J']=float(gradient);save();current,seed=candidate,tangent
 report.update(status='measured',stage='complete',coherent_cumulative_circulation_JVP_staged_checks_verified=True,complete_carried_fields=176,complete_floating_tangents=164,total_horizon_seconds=float(current.variables.time),scope='Validated first-interval primal/tangent reused with exact template/seed transfer plus two new native JVPs. Original circulation direction through all3intervals and the first active funding constraint. Full physical primal/implicit/energy/background/tracer/funding derivative checks only; whole-window FD/Taylor/useful prediction, reverse/replay and numerical-accuracy gates remain required. RK error-diagnostic precision unsupported. No ordinary rerun,interval4,othercontrols or adoption claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_evaluations','AD_calls','cumulative_work_derivative_J','coherent_cumulative_circulation_JVP_staged_checks_verified','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
