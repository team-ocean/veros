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
from native_midpoint_background_contribution_probe_v4 import install as install_ample
from native_midpoint_background_contribution_probe_v5 import install as install_active
from native_capped_full_simulation_v4 import simulation
from veros.core import utilities
B=Path(__file__).resolve().parent;SP=B/'native-repaired-horizon-finite-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-repaired-horizon-finite-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',checks=[],native_evaluations=0,operator_evaluations=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.),cases=[])
def ref(p):p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name

report.update(producer=ref(__file__),specification=ref(SP));save()
try:
 checked(SPEC['producer'])
 for item in SPEC['sources']:checked(item)
 baseline=json.loads(checked(SPEC['native_primal']).read_text());primary=json.loads(checked(baseline['specification']).read_text());source=json.loads(checked(primary['source_specification']).read_text());origin=json.loads(checked(source['native_configuration']).read_text());a=read(origin['cases'][0]['initial']);base=read(source['unperturbed_initial']);s=dict(baseline['settings'],AB_eps=.1);matched=json.loads(checked(SPEC['matched_active']).read_text());check(matched['matched_active_baseline_and_tangent_verified'],'matched repaired active baseline/tangent prerequisite');old_batch=json.loads(checked(SPEC['stopped_finite_batch']).read_text());audit_template=json.loads(checked(SPEC['audit_template']).read_text())
 for item,names in [(source['fixture_helper'],{'fixture','stratification'}),(primary['carry_helper'],{'snapshot','restore'})]:
  p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 data=fixture(a,base,64,1.,s);initial=dict(temp=data['temp'],salt=data['salt'],u=data['u'],w=data['w'],tke=data['energy'],bank=data['bank'],forcing=data['forcing']);report['carry_schema']=baseline['carry_schema'];report['cases']=[];runtime=collect(dict(setup='native_repaired_horizon_finite_v1',device='cpu'),source_directory=OUT/'sources');report['provenance']=runtime
 for name in ('runtime','versions','native_extensions','cpu_affinity'):check(runtime[name]==baseline['provenance'][name],'same runtime '+name)
 def prepare(install_function):
  policy=install_function();model=simulation(initial=initial,dt_seconds=s['dt_mom']);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);check(dict(model.state.settings.items())==s,'same physical settings in each phase');return model,prepared,policy
 def interval(prepared,model,policy,current,case,number,phase):
  index=SPEC['controls_order'].index(case['control']);label='case-'+str(index)+'-interval-'+str(number);initial_ref,schema=snapshot(OUT/(label+'-initial.npz'),current);incoming=read(initial_ref);previous_raw=json.loads(checked(case['prefix_native'] if number==2 else case['steps'][-1]['native']).read_text());previous=read(previous_raw['endpoint']);check(schema==report['carry_schema'] and incoming.keys()==previous.keys() and all(np.array_equal(incoming[n],previous[n]) for n in previous),'exact176-field nonlinear control/history chain');prepared.install(current,model.state);q=np.asarray(policy['transport_generator'](model.state));report['operator_evaluations']+=1;p=OUT/(label+'-incoming-generator.npz');np.savez_compressed(p,generator=q);report.update(stage=phase+'-native-'+label,native_evaluations=report['native_evaluations']+1);save();check(report['native_evaluations']<=5,'five remaining intervals maximum');final,_=prepared.step(current);jax.block_until_ready(final);endpoint_ref,schema=snapshot(OUT/(label+'-endpoint.npz'),final);prepared.check_status(final);point=read(endpoint_ref);stats={n:float(point['research_capped_'+n]) for n in ('root_residual','RK_status','RK_accepted','RK_rejected','minimum_stage_energy')};raw=dict(status='measured',producer=ref(__file__),specification=ref(SP),control=case['control'],epsilon=case['epsilon'],sign=case['sign'],interval=number,policy_phase=phase,settings=s,carry_schema=report['carry_schema'],initial=initial_ref,endpoint=endpoint_ref,transport_generator=ref(p),component_statistics=stats,native_evaluations=1,AD_calls=0);cp=OUT/(label+'-report.json');cp.write_text(json.dumps(raw,indent=2)+'\n');entry=dict(interval=number,native=ref(cp),initial=initial_ref,endpoint=endpoint_ref,policy_phase=phase);case['steps'].append(entry);save();check(schema==report['carry_schema'] and all(np.isfinite(point[n]).all() for n in point),'complete finite nonlinear endpoint');check(stats['root_residual']<=1e-13 and stats['RK_status']==0 and stats['minimum_stage_energy']>=0 and np.all(point['tke'][2:-2,2:-2,:,int(point['tau'])]>=0) and np.all(point['research_background_energy']>=0),'original root/RK/strict nonnegative stores');check(float(point['time'])==number*s['dt_mom'],'same physical horizon');spec=dict(audit_template,native=ref(cp),primary_specification=ref(SP),question='Does this original signed point retain all physical criteria under the explicit ample/repaired-active phase composition?');asp=OUT/(label+'-audit-specification.json');asp.write_text(json.dumps(spec,indent=2)+'\n');ao=OUT/(label+'-audit');report.update(stage=phase+'-independent-'+label,reference_RK45_integrations=report.get('reference_RK45_integrations',0)+1);save();completed=subprocess.run([sys.executable,checked(spec['producer']),str(asp),str(ao)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);(OUT/(label+'-audit.log')).write_text(completed.stdout);audit=json.loads((ao/'result.json').read_text());entry.update(audit=ref(ao/'result.json'),audit_specification=ref(asp));save();check(completed.returncode==0 and audit['complete_native_capped_primal_verified'],'independent original physical gates');entry.update(mixing_work_J=audit['mixing_work_J'],background_limited_columns=audit['background_limited_columns']);check(audit['background_limited_columns']==(0 if number==2 else 128),'original observed ample/limited phase regime');return entry
 for prefix in SPEC['prefix_points']:
  raw=json.loads(checked(prefix['native']).read_text());audit=json.loads(checked(prefix['physical_audit']).read_text());check(audit['complete_native_capped_primal_verified'] and raw['control']==prefix['control'],'accepted nonlinear first interval');case=dict(control=prefix['control'],epsilon=prefix['epsilon'],sign=prefix['sign'],prefix_native=prefix['native'],prefix_audit=prefix['physical_audit'],steps=[]);report['cases'].append(case)
  prior=next((c for c in old_batch['cases'] if c['control']==case['control']),None)
  if prior is not None:
   entry=prior['steps'][0];old_audit=json.loads(checked(entry['audit']).read_text());check(entry['interval']==2 and old_audit['complete_native_capped_primal_verified'] and old_audit['background_limited_columns']==0,'accepted unchanged ample second interval reused');case['steps'].append(dict(entry,mixing_work_J=old_audit['mixing_work_J'],background_limited_columns=0,policy_phase='ample-V17',reused=True))
 model,prepared,policy=prepare(install_ample);report['ample_policy']={n:v for n,v in policy.items() if not callable(v)}
 for case in report['cases']:
  if case['steps']:continue
  raw=json.loads(checked(case['prefix_native']).read_text());current=restore(raw['endpoint'],prepared.pack(model.state),report['carry_schema']);interval(prepared,model,policy,current,case,2,'ample-V17')
 # All V17 calls finish before installation of the repaired active policy.
 model,prepared,policy=prepare(install_active);report['active_policy']={n:v for n,v in policy.items() if not callable(v)}
 for case in report['cases']:
  if case['control']==.9997:
   repaired=json.loads(checked(SPEC['reused_repaired_native']).read_text());audit=json.loads(checked(SPEC['reused_repaired_audit']).read_text());previous=json.loads(checked(case['steps'][-1]['native']).read_text());incoming=read(repaired['initial']);old=read(previous['endpoint']);check(audit['complete_native_capped_primal_verified'] and incoming.keys()==old.keys() and all(np.array_equal(incoming[n],old[n]) for n in old),'exact corrected negative.0003active point reused');case['steps'].append(dict(interval=3,native=SPEC['reused_repaired_native'],audit=SPEC['reused_repaired_audit'],audit_specification=audit['specification'],initial=repaired['initial'],endpoint=repaired['endpoint'],mixing_work_J=audit['mixing_work_J'],background_limited_columns=128,policy_phase='active-V18',reused=True))
  else:
   previous=json.loads(checked(case['steps'][-1]['native']).read_text());current=restore(previous['endpoint'],prepared.pack(model.state),report['carry_schema']);interval(prepared,model,policy,current,case,3,'active-V18')
  prefix_audit=json.loads(checked(case['prefix_audit']).read_text());case['cumulative_mixwork_J']=float(np.longdouble(prefix_audit['mixing_work_J'])+sum(np.longdouble(step['mixing_work_J']) for step in case['steps']));save()
 check(report['native_evaluations']==5 and report['operator_evaluations']==5 and report['AD_calls']==0 and report['reference_RK45_integrations']==5,'five remaining ordinary points and independent audits');report.update(status='measured',stage='complete',scope='Explicit original accepted V17ample prefixes/second phases and repaired V18active third phases at original four signed circulation points. All176fields carried exactly; five missing intervals computed and exact repaired negative.0003point reused. Original negative-store V17batch stays failed. Full cumulative FD/Taylor/useful prediction awaits saved verification; reverse/replay and numerical accuracy remain open. No radius/physics/tolerance change,clipping or interval4.');save()
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_evaluations','reference_RK45_integrations','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
