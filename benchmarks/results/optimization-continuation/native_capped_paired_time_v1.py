"""Four original native circulation perturbations with complete state captures."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import ast,copy,hashlib,json,time,traceback,zipfile,subprocess,sys
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from native_midpoint_background_contribution_probe_v2 import install
from native_capped_full_simulation_v3 import simulation
from veros.core import utilities
B=Path(__file__).resolve().parent;SP=B/'native-capped-paired-time-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-capped-paired-time-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',checks=[],native_evaluations=0,operator_evaluations=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.),cases=[])
def ref(p):p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name

report.update(producer=ref(__file__),specification=ref(SP));save()
try:
 checked(SPEC['producer']);baseline=json.loads(checked(SPEC['native_primal']).read_text());audit=json.loads(checked(SPEC['reverse_verification']).read_text());check(audit['complete_cotangents_finite'] and audit['replay_bitwise_exact'],'physical native adjoint/forward and complete replay verified');source=json.loads(checked(SPEC['source_specification']).read_text());original=json.loads(checked(source['native_configuration']).read_text());a=read(original['cases'][0]['initial']);base=read(source['unperturbed_initial']);s=baseline['settings']
 for item in SPEC['sources']:checked(item)
 for item,names in [(source['fixture_helper'],{'fixture','stratification'}),(SPEC['carry_helper'],{'snapshot','restore'})]:
  p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 data=fixture(a,base,64,1.,s);initial=dict(temp=data['temp'],salt=data['salt'],u=data['u'],w=data['w'],tke=data['energy'],bank=data['bank'],forcing=data['forcing']);policy=install();model=simulation(initial=initial,dt_seconds=s['dt_mom']/2);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);report.update(settings=dict(model.state.settings.items()),carry_schema=baseline['carry_schema'],policy={n:v for n,v in policy.items() if not callable(v)},provenance=collect(dict(setup='native_capped_full_finite_v1',device='cpu'),source_directory=OUT/'sources'));check(all(value==s[n] for n,value in report['settings'].items() if n not in ('dt_mom','dt_tracer','runlen')) and report['settings']['dt_mom']==report['settings']['dt_tracer']==s['dt_mom']/2,'only timestep and run length settings change');before=restore(baseline['initial'],prepared.pack(model.state),report['carry_schema']);old=read(baseline['initial'])
 for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==baseline['provenance'][name],'same runtime '+name)
 check(json.loads(checked(SPEC['oracle_calibration']).read_text())['status']=='verified','changed independent current-state oracle calibrated before native calls')
 audit_template=json.loads(checked(SPEC['audit_template']).read_text())
 for control,coarse in [(1.,baseline),(1.001,json.loads(checked(SPEC['coarse_useful_native']).read_text()))]:
  current=restore(coarse['initial'],prepared.pack(model.state),report['carry_schema']);level=dict(control=control,coarse_initial=coarse['initial'],steps=[]);report['cases'].append(level)
  for half in range(2):
   label=('baseline' if control==1. else 'useful')+'-'+str(half);initial_ref,schema=snapshot(OUT/(label+'-initial.npz'),current);check(schema==report['carry_schema'],'complete halfstep input schema');input_values=read(initial_ref)
   if half==0:
    prior=read(coarse['initial']);check(input_values.keys()==prior.keys() and all(np.array_equal(input_values[n],prior[n]) for n in prior),'all173 initial fields bitwise coarse-exact')
   else:
    check(initial_ref['sha256']==level['steps'][-1]['endpoint']['sha256'],'all173 carried fields retained between halfsteps')
   prepared.install(current,model.state);operator=np.asarray(policy['transport_generator'](model.state));report['operator_evaluations']+=1;p=OUT/(label+'-incoming-generator.npz');np.savez_compressed(p,generator=operator);operator_ref=ref(p);report.update(stage='native-'+label,native_evaluations=report['native_evaluations']+1);save();check(report['native_evaluations']<=SPEC['budget']['native_evaluations'],'frozen native request budget');final,_=prepared.step(current);jax.block_until_ready(final);endpoint_ref,schema=snapshot(OUT/(label+'-endpoint.npz'),final);check(schema==report['carry_schema'],'complete halfstep endpoint schema');prepared.check_status(final);v=read(endpoint_ref);ti=int(v['tau']);stats={n:float(v['research_capped_'+n]) for n in ('root_residual','RK_status','RK_accepted','RK_rejected','minimum_stage_energy')};child=dict(status='measured',producer=ref(__file__),specification=ref(SP),control=control,halfstep=half,settings=report['settings'],carry_schema=report['carry_schema'],initial=initial_ref,endpoint=endpoint_ref,transport_generator=operator_ref,component_statistics=stats,native_evaluations=1,AD_calls=0);child_path=OUT/(label+'-report.json');child_path.write_text(json.dumps(child,indent=2)+'\n');level['steps'].append(dict(native=ref(child_path),initial=initial_ref,endpoint=endpoint_ref));save();check(all(np.isfinite(v[n]).all() for n in v),'complete finite native halfstep carry');check(stats['root_residual']<=1e-13 and stats['RK_status']==0 and stats['minimum_stage_energy']>=0 and np.all(v['tke'][2:-2,2:-2,:,ti]>=0) and np.all(v['research_background_energy']>=0),'original native halfstep root/RK/positivity')
   audit_spec=dict(audit_template,native=ref(child_path),question='Does this actual carried halfstep satisfy the unchanged independent physical criteria?');audit_sp=OUT/(label+'-audit-specification.json');audit_sp.write_text(json.dumps(audit_spec,indent=2)+'\n');audit_out=OUT/(label+'-audit');report.update(stage='independent-'+label);save()
   checked(audit_spec['producer'])
   for dependency in audit_spec['sources']:checked(dependency)
   completed=subprocess.run([sys.executable,audit_spec['producer']['path'],str(audit_sp),str(audit_out)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);(OUT/(label+'-audit.log')).write_text(completed.stdout);audit_report=json.loads((audit_out/'result.json').read_text());level['steps'][-1].update(audit=ref(audit_out/'result.json'),audit_specification=ref(audit_sp));save();check(completed.returncode==0 and audit_report['status']=='verified','independent unchanged halfstep physical gates');current=final
  check(float(current.variables.time)==SPEC['horizon_seconds'],'same final physical time without reset');level['cumulative_work_J']=float(sum(np.longdouble(json.loads(checked(step['audit']).read_text())['mixing_work_J']) for step in level['steps']));save()
 check(report['native_evaluations']==4 and report['operator_evaluations']==4 and report['AD_calls']==0,'four native halfsteps and no derivatives')
 effect=float(np.longdouble(report['cases'][1]['cumulative_work_J'])-np.longdouble(report['cases'][0]['cumulative_work_J']));shift=effect-SPEC['frozen_coarse_effect_J'];report.update(status='measured',stage='complete',fine_effect_J=effect,coarse_effect_J=SPEC['frozen_coarse_effect_J'],effect_shift_J=shift,original_effect_shift_limit_J=SPEC['effect_shift_limit_J'],paired_time_screen_passed=abs(shift)<=SPEC['effect_shift_limit_J'],scope='Two carried halfsteps at the original baseline/useful circulation inputs and same original horizon. Every173-field checkpoint and independent current-state physical audit retained. Paired screen only; no continuum time bound, longer response, inference or adoption claim.');save()
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_evaluations','fine_effect_J','effect_shift_J','original_effect_shift_limit_J','paired_time_screen_passed','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
