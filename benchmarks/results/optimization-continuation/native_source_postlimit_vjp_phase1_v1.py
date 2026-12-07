"""Complete-input native adjoint of the physical capped mixing work."""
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
from veros.checkpointing import CheckpointedIntegrator,BinomialSchedule
B=Path(__file__).resolve().parent;SP=B/'native-source-postlimit-vjp-phase1-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-source-postlimit-vjp-phase1-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],native_evaluations=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.))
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
class ObservedFunction:
 def __init__(self,function,name):self.function=function;self.name=name
 def __call__(self,*arguments):
  tracing=any(isinstance(v,jax.core.Tracer) for v in jax.tree.leaves(arguments));report['stage']=self.name+('-shape-trace' if tracing else '-dispatch');report.setdefault('phase_history',[]).append(dict(stage=report['stage'],seconds=time.perf_counter()-START));save();value=self.function(*arguments)
  if not tracing:
   jax.block_until_ready(value)
   if self.name=='reverse' and 'captured_raw_gradient' not in report:report['captured_raw_gradient']=arrays('raw-complete-input-gradient',floating(value[0]));report['captured_raw_reverse_status']=arrays('raw-reverse-status',dict(failure_code=value[2][0],failed_iteration=value[2][1]))
   if self.name=='forward' and 'captured_raw_endpoint' not in report:report['captured_raw_endpoint'],_=snapshot(OUT/'raw-forward-endpoint.npz',value[0])
  report['stage']=self.name+('-shape-ready' if tracing else '-ready');report['phase_history'].append(dict(stage=report['stage'],seconds=time.perf_counter()-START));save();return value
 def __getattr__(self,name):return getattr(self.function,name)
 def lower(self,*arguments):
  report['stage']=self.name+'-profile-lowering';report.setdefault('phase_history',[]).append(dict(stage=report['stage'],seconds=time.perf_counter()-START));save();return self.function.lower(*arguments)

report.update(producer=ref(__file__),specification=ref(SP));save()
try:
 checked(SPEC['producer']);jvp=json.loads(checked(SPEC['prefix_JVP']).read_text());post=json.loads(checked(SPEC['postlimit_JVP']).read_text());finite=json.loads(checked(SPEC['finite_verification']).read_text());check(jvp['changed_source_cumulative_JVP_staged_checks_verified'] and post['postlimit_cumulative_JVP_staged_checks_verified'] and finite['postlimit_cumulative_finite_prediction_verified'],'original four-step tangent and finite prediction prerequisites');phase=SPEC['phase'];stage=jvp['cases'][phase-1];baseline=json.loads(checked(stage['ordinary_native']).read_text());origin=json.loads(checked(SPEC['fixture_native']).read_text());primary=json.loads(checked(origin['specification']).read_text());source=json.loads(checked(primary['source_specification']).read_text());original=json.loads(checked(source['native_configuration']).read_text());a=read(original['cases'][0]['initial']);base=read(source['unperturbed_initial']);s=baseline['settings'];forward=dict(physical_work_derivative_J=float(sum(L(c['stage_checks']['physical_work_derivative_J']) for c in jvp['cases'][phase-1:])+L(post['cases'][0]['stage_checks']['physical_work_derivative_J'])));previous=json.loads(checked(SPEC['downstream_reverse']).read_text());check(previous['status']=='measured','downstream reverse prerequisite');downstream=read(previous['gradient']);check(len(downstream)==164 and all(np.isfinite(v).all() for v in downstream.values()),'complete finite downstream164cotangents');report['downstream_gradient']=arrays('downstream-gradient',downstream);transferred=read(report['downstream_gradient']);check(transferred.keys()==downstream.keys() and all(np.array_equal(transferred[n],v) for n,v in downstream.items()),'exact full downstream cotangent transfer')
 for item in SPEC['sources']:checked(item)
 for item,names in [(source['fixture_helper'],{'fixture','stratification'}),(primary['carry_helper'],{'snapshot','restore'})]:
  p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 data=fixture(a,base,64,1.,s);initial=dict(temp=data['temp'],salt=data['salt'],u=data['u'],w=data['w'],tke=data['energy'],bank=data['bank'],forcing=data['forcing']);policy=install();model=simulation(initial=initial,dt_seconds=s['dt_mom']);
 with model.state.settings.unlock():model.state.settings.AB_eps=s['AB_eps']
 prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);report.update(settings=dict(model.state.settings.items()),carry_schema=baseline['carry_schema'],policy={n:v for n,v in policy.items() if not callable(v)},provenance=collect(dict(setup='native_capped_full_work_vjp_v1',device='cpu'),source_directory=OUT/'sources'));check(report['settings']==s,'unchanged complete native physical settings')
 for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==origin['provenance'][name],'same runtime '+name)
 before=restore(baseline['initial'],prepared.pack(model.state),report['carry_schema']);report['initial'],schema=snapshot(OUT/'initial.npz',before);check(schema==report['carry_schema'],'complete input schema');actual=read(report['initial']);old=read(baseline['initial']);check(actual.keys()==old.keys() and all(np.array_equal(actual[n],old[n]) for n in old),'exact176field original input')
 def terminal(carry):
  v=carry.variables;width=v.dzw.at[-1].multiply(.5);work=s['rho_0']*s['dt_mom']*jnp.sum(v.kappaM[2:-2,2:-2,:3]*v.research_capped_nmid[2:-2,2:-2,:3]*v.area_t[2:-2,2:-2,None]*width[:3]);fields=floating(carry);assert fields.keys()==downstream.keys();return work+sum(jnp.sum(fields[n]*jnp.asarray(downstream[n])) for n in downstream)
 driver=CheckpointedIntegrator(prepared,terminal_objective=terminal,reverse_compiler_options=SPEC['reverse_compiler_options']);driver._forward=ObservedFunction(driver._forward,'forward');driver._reverse=ObservedFunction(driver._reverse,'reverse');driver._terminal=ObservedFunction(driver._terminal,'terminal');report.update(stage='complete-native-work-VJP',native_evaluations=1,AD_calls=1);save();result=driver.value_and_grad(before,n_steps=1,schedule=BinomialSchedule(1,ram_checkpoints=1),checkpoint_device=jax.devices('cpu')[0]);jax.block_until_ready(result.gradient);report['statistics']=result.statistics;report['gradient']=arrays('complete-input-gradient',floating(result.gradient));report['endpoint'],schema=snapshot(OUT/'endpoint.npz',result.final);report['objective']=arrays('objective',dict(value=result.value));check(schema==report['carry_schema'],'complete output schema');prepared.check_status(result.final);value=read(report['endpoint']);expected=read(baseline['endpoint']);grad=read(report['gradient']);direction=read(stage['incoming_tangent']);check(grad.keys()==direction.keys(),'complete floating native input gradient');report['nonfinite']={n:dict(count=int(np.sum(~np.isfinite(v))),first_indices=np.argwhere(~np.isfinite(v))[:8].tolist()) for n,v in grad.items() if not np.isfinite(v).all()};report['replay_bitwise_parity']={n:bool(np.array_equal(value[n],expected[n])) for n in expected};save();check(not report['nonfinite'],'finite complete native input cotangents');check(all(report['replay_bitwise_parity'].values()),'exact176field checkpoint replay');check(result.statistics['forward_steps']==1 and result.statistics['recomputed_steps']==1 and result.statistics['reverse_steps']==1,'bounded one-step checkpoint forward/recompute/reverse counts')
 pieces={n:np.sum(grad[n].astype(L)*direction[n].astype(L)) for n in grad};gradient=sum(pieces.values());batch=json.loads(checked(SPEC['finite_batch']).read_text());points={row['sign']:sum(L(json.loads(checked(step['audit']).read_text())['mixing_work_J']) for step in row['prefix'][phase-1:]+row['steps']) for row in batch['cases'] if row['epsilon']==.0003};reference=dict(grouped_FD=[dict(work_FD_J=float((points[1]-points[-1])/L('.0006')))]);target=L(forward['physical_work_derivative_J']);report.update(physical_work_derivative_J=float(gradient),native_forward_work_derivative_J=float(target),independent_work_derivative_J=reference['grouped_FD'][-1]['work_FD_J'],control_contraction_by_field_J={n:float(v) for n,v in pieces.items() if v!=0},transpose_absolute_error_J=float(abs(gradient-target)));save();check(np.isclose(gradient,target,rtol=SPEC['criteria']['transpose_rtol'],atol=SPEC['criteria']['transpose_atol']),'complete native work forward/reverse contraction');check(np.isclose(gradient,L(reference['grouped_FD'][-1]['work_FD_J']),rtol=SPEC['criteria']['FD_relative'],atol=SPEC['criteria']['FD_absolute']),'independent actual finite-difference physical work reverse gradient')
 r=(slice(2,-2),slice(2,-2));width=value['dzw'].astype(L).copy();width[-1]/=2;actual_work=L(s['rho_0'])*L(s['dt_mom'])*np.sum(value['kappaM'][r][...,:3].astype(L)*value['research_capped_nmid'][r][...,:3].astype(L)*value['area_t'][r][...,None].astype(L)*width[:3]);audit=json.loads(checked(stage['ordinary_audit']).read_text());report.update(physical_interval_work_J=float(actual_work),auxiliary_adjoint_objective_value=float(np.asarray(result.value)),auxiliary_objective_is_physical_work=False);check(abs(L(audit['mixing_work_J'])-actual_work)<=L('.01'),'original replayed physical work .01Jbudget');check(np.isfinite(np.asarray(result.value)).all(),'finite auxiliary adjoint objective');check(report['native_evaluations']==1 and report['AD_calls']==1,'frozen native reverse request count');report.update(status='measured',stage='complete',complete_cumulative_tail_VJP_verified=True,phase=phase,scope='Discrete adjoint composition of the original V19source/probe7map including its fourth post-limit interval. Full164downstream cotangents transfer exactly and all176primal fields replay bitwise. Auxiliary objective adds local physical work and downstream linear cotangent action; its scalar is not physical cumulative work. All164input cotangents finite and original circulation contraction matches corresponding forward tail and actual signed differences. Only phase1 completes the four-interval contraction. No arbitrary near-zero-bank input derivative precision,normalizedRKdiagnostic accuracy,time/spatial refinement at4H,longer-horizon,inference or adoption claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_evaluations','AD_calls','complete_native_physical_work_VJP_verified','physical_work_derivative_J','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
