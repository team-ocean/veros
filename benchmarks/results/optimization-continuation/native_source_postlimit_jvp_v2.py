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
from native_midpoint_background_contribution_probe_v7 import install
from native_capped_full_simulation_v4 import simulation
from veros.core import utilities
B=Path(__file__).resolve().parent;SP=B/'native-source-postlimit-jvp-v2-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-source-postlimit-jvp-v2-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],native_evaluations=0,AD_calls=0,control_AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.))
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
 trajectory=json.loads(checked(SPEC['postlimit_physical']).read_text());prefix=json.loads(checked(SPEC['prefix_JVP']).read_text());check(trajectory['postlimit_original_signed_physical_trajectories_verified'] and prefix['changed_source_cumulative_JVP_staged_checks_verified'],'all original post-limit physical states and complete previous tangent prerequisite');rows=[None,None,None,trajectory['cases'][0]['steps'][0]];baseline=json.loads(checked(rows[3]['native']).read_text());primary=json.loads(checked(baseline['specification']).read_text());source=json.loads(checked(primary['source_specification']).read_text());origin=json.loads(checked(source['native_configuration']).read_text());a=read(origin['cases'][0]['initial']);base=read(source['unperturbed_initial']);s=baseline['settings'];report['prefix_JVP']=SPEC['prefix_JVP']
 for item,names in [(source['fixture_helper'],{'fixture','stratification'}),(primary['carry_helper'],{'snapshot','restore'}),(SPEC['cn_helper'],{'cn'})]:
  p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 data=fixture(a,base,64,1.,s);fixture_initial=dict(temp=data['temp'],salt=data['salt'],u=data['u'],w=data['w'],tke=data['energy'],bank=data['bank'],forcing=data['forcing']);policy=install();preparations={}
 for label,epsilon in [('subsequent',.1)]:
  model=simulation(initial=fixture_initial,dt_seconds=s['dt_mom'])
  with model.state.settings.unlock():model.state.settings.AB_eps=epsilon
  prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);settings=dict(model.state.settings.items());check(all(v==s[n] for n,v in settings.items() if n!='AB_eps') and settings['AB_eps']==epsilon,'only original declared momentum startup phase differs');preparations[label]=(model,prepared,settings)
 report.update(carry_schema=baseline['carry_schema'],settings_by_phase={n:v[2] for n,v in preparations.items()},policy={n:v for n,v in policy.items() if not callable(v)},provenance=collect(dict(setup='native_source_cumulative_jvp_v1',device='cpu'),source_directory=OUT/'sources'),cases=[])
 for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==trajectory['provenance'][name],'same runtime '+name)
 previous_primal=prefix['cases'][-1]['primal'];previous_seed=prefix['cases'][-1]['carry_tangent'];gradient=sum(L(c['stage_checks']['physical_work_derivative_J']) for c in prefix['cases']);report['prefix_cumulative_work_derivative_J']=float(gradient);from symmetric_tangent_checks_v2 import verify_stage
 for interval in (4,):
  model,prepared,settings=preparations['startup' if interval==1 else 'subsequent'];target_raw=json.loads(checked(rows[interval-1]['native']).read_text());target_audit=json.loads(checked(rows[interval-1]['audit']).read_text());check(target_audit['complete_native_capped_primal_verified'] and target_raw['settings']==settings,'same-phase independently verified ordinary checkpoint');current=restore(previous_primal,prepared.pack(model.state),report['carry_schema']);saved_seed=read(previous_seed)
  def controlled(delta):
   variables={name:value+delta*jnp.asarray(saved_seed[name]) for name,value in current.variables.items() if np.issubdtype(value.dtype,np.floating)};candidate=prepared.replace_variables(current,**variables);diagnostics={}
   for name,values in current.diagnostics.items():
    changed=copy.copy(values)
    with changed.unlock():changed.update({field:value+delta*jnp.asarray(saved_seed['diagnostic_'+name+'_'+field]) for field,value in values.items() if np.issubdtype(value.dtype,np.floating)})
    diagnostics[name]=changed
   return candidate._replace(diagnostics=diagnostics)
  before,seed=jax.jvp(controlled,(jnp.asarray(0.),),(jnp.asarray(1.),));report['control_AD_calls']+=1;label='interval-'+str(interval);entry=dict(interval=interval,ordinary_native=rows[interval-1]['native'],ordinary_audit=rows[interval-1]['audit']);report['cases'].append(entry);entry['initial'],schema=snapshot(OUT/(label+'-initial.npz'),before);entry['incoming_tangent']=arrays(label+'-incoming-tangent',floating(seed));incoming=read(entry['initial']);dincoming=read(entry['incoming_tangent']);old=read(previous_primal);check(schema==report['carry_schema'] and incoming.keys()==old.keys() and all(np.array_equal(incoming[n],old[n]) for n in old),'exact176field propagated ADprimal transfer');check(dincoming.keys()==saved_seed.keys() and all(np.array_equal(dincoming[n],saved_seed[n]) for n in saved_seed),'exact164field propagated tangent transfer');check(all(v.dtype==jax.dtypes.float0 for v in jax.tree.leaves(seed) if not np.issubdtype(v.dtype,np.floating)),'integer/status tangent zeros');prepared.install(before,model.state);report.update(stage='native-JVP-'+label,native_evaluations=report['native_evaluations']+1,AD_calls=report['AD_calls']+1);save();check(report['native_evaluations']<=1,'one post-limit model JVPrequest maximum');candidate,tangent=jax.jvp(lambda carry:prepared.step(carry)[0],(before,),(seed,));jax.block_until_ready((candidate,tangent));entry['primal'],schema=snapshot(OUT/(label+'-primal.npz'),candidate);entry['carry_tangent']=arrays(label+'-tangent',floating(tangent));save();prepared.check_status(candidate);value=read(entry['primal']);fields=read(entry['carry_tangent']);target=read(target_raw['endpoint']);entry['nonfinite']={name:int(np.sum(~np.isfinite(v))) for name,v in fields.items() if not np.isfinite(v).all()};entry['primal_bitwise_parity']={name:bool(np.array_equal(value[name],target[name])) for name in value};save();check(schema==report['carry_schema'] and len(value)==176 and len(fields)==164 and not entry['nonfinite'],'complete finite changed-map native tangent');check(all(np.isfinite(v).all() for v in value.values()),'finite full native primal')
  for name,actual in value.items():
   if name=='research_capped_trace':
    original=target[name];active=actual[:,1]>0;entry['strict_error_trace_parity_passed']=bool(np.allclose(actual,original,rtol=1e-12,atol=1e-11));entry['error_trace_maximum_difference']=float(np.max(abs(actual[:,2]-original[:,2])));save();check(all(np.array_equal(actual[:,i],original[:,i]) for i in (0,1,3,5)),'exact adaptive time/step/acceptance/status path');check(np.allclose(actual[:,4],original[:,4],rtol=1e-11,atol=1e-16) and np.all(actual[:,4]>=0),'original moment accuracy for evolved minimum-energy values');check(np.isfinite(actual).all() and np.all(actual[active,2]>=0) and np.max(actual[active,2])<.9**8,'original acceptance and maximum-step branch');continue
   moment=name in ('tke','tke_diss','research_capped_mean_energy','research_capped_mean_kappa','research_capped_mean_heat','research_capped_minimum_stage_energy');rtol,atol=(1e-11,1e-16) if moment else (1e-12,1e-11);check(np.allclose(actual,target[name],rtol=rtol,atol=atol),'original physical primal parity '+name)
  tt=int(value['tau']);check(np.all(value['tke'][2:-2,2:-2,:,tt]>=0) and np.all(value['research_background_energy']>=0),'original strict physical store positivity');check(value['research_capped_root_residual']<=1e-13 and value['research_capped_RK_status']==0,'original primal root and RK status');r=(slice(2,-2),slice(2,-2));width=value['dzw'].astype(L).copy();width[-1]/=2;work=L(s['rho_0'])*L(s['dt_mom'])*np.sum(value['kappaM'][r][...,:3].astype(L)*value['research_capped_nmid'][r][...,:3].astype(L)*value['area_t'][r][...,None].astype(L)*width[:3]);entry['physical_primal_work_J']=float(work);check(abs(work-L(target_audit['mixing_work_J']))<=L('.01'),'original primal point-work .01J consistency');save();entry['stage_checks']=verify_stage(incoming,dincoming,value,fields,settings,cn,SPEC['criteria']);gradient+=L(entry['stage_checks']['physical_work_derivative_J']);report['cumulative_work_derivative_J']=float(gradient);save();previous_primal=entry['primal'];previous_seed=entry['carry_tangent']
 check(report['native_evaluations']==report['AD_calls']==report['control_AD_calls']==1,'one new model derivative call and one exact seed transfer');report.update(status='measured',stage='complete',postlimit_cumulative_JVP_staged_checks_verified=True,complete_carried_fields=176,complete_floating_tangents=164,total_horizon_seconds=float(candidate.variables.time),scope='One new fourth native V19source/probe7JVPstep immediately after the background bank limits. Complete previous176fielddifferentiated primal and164tangent continue exactly,without resetting to the ordinary state. Independent complex CNfriction/source,tracer/funding derivatives,implicit root and propagated local/global energy/background identities required at original bounds. Earlier three derivative contributions retained exactly. Extended full signed finite/Taylor/useful prediction,reverse/replay and time/spatial remain separate. NormalizedRKerror diagnostic precision and arbitrary near-zero bank input derivatives unsupported. No longer-time,inference or adoption claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_evaluations','AD_calls','cumulative_work_derivative_J','postlimit_cumulative_JVP_staged_checks_verified','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
