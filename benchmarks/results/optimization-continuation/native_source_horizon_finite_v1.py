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
from native_midpoint_background_contribution_probe_v7 import install
from native_capped_full_simulation_v4 import simulation
from veros.core import utilities
B=Path(__file__).resolve().parent;SP=B/'native-source-horizon-finite-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-source-horizon-finite-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',checks=[],native_evaluations=0,operator_evaluations=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.),cases=[])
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
 products=json.loads(checked(SPEC['accepted_JVP']).read_text());check(products['changed_source_cumulative_JVP_staged_checks_verified'],'changed-map full cumulative tangent prerequisite');trajectory=json.loads(checked(SPEC['accepted_trajectory']).read_text());time_check=json.loads(checked(SPEC['time_verification']).read_text());check(trajectory['status']=='measured' and time_check['paired_time_screen_passed'],'accepted same-map physical/time trajectory');initial_points=json.loads(checked(SPEC['initial_points']).read_text());baseline=json.loads(checked(trajectory['cases'][0]['coarse'][0]['native']).read_text());baseline_initial=read(baseline['initial']);s=dict(baseline['settings'],AB_eps=.1);primary=json.loads(checked(baseline['specification']).read_text());source=json.loads(checked(primary['source_specification']).read_text());origin=json.loads(checked(source['native_configuration']).read_text());a=read(origin['cases'][0]['initial']);base=read(source['unperturbed_initial'])
 for item,names in [(source['fixture_helper'],{'fixture','stratification'}),(SPEC['carry_helper'],{'snapshot','restore'})]:
  p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 data=fixture(a,base,64,1.,s);initial=dict(temp=data['temp'],salt=data['salt'],u=data['u'],w=data['w'],tke=data['energy'],bank=data['bank'],forcing=data['forcing']);policy=install();preparations={};report.update(carry_schema=baseline['carry_schema'],policy={n:v for n,v in policy.items() if not callable(v)},provenance=collect(dict(setup='native_source_horizon_finite_v1',device='cpu'),source_directory=OUT/'sources'))
 for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==trajectory['provenance'][name],'same runtime '+name)
 for label,epsilon in [('startup',-.5),('subsequent',.1)]:
  model=simulation(initial=initial,dt_seconds=s['dt_mom'])
  with model.state.settings.unlock():model.state.settings.AB_eps=epsilon
  prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);settings=dict(model.state.settings.items());check(all(v==s[n] for n,v in settings.items() if n!='AB_eps') and settings['AB_eps']==epsilon,'original physical settings/startup phase');preparations[label]=(model,prepared,settings)
 audit_template=json.loads(checked(SPEC['audit_template']).read_text());audit_template.update(producer=SPEC['audit_producer'],primary_specification=ref(SP),change='Same V19source/probe7ordinary signed-control trajectories,independent evolving-source/tight-bank reference,all original criteria.');audit_template['sources'] += [SPEC['reference']]
 for index,point in enumerate(initial_points['cases']):
  original=json.loads(checked(point['native']).read_text());initial_ref=original['initial'];old=read(initial_ref);check(old.keys()==baseline_initial.keys() and len(old)==176 and all(np.array_equal(old[n],baseline_initial[n]) for n in old if n not in ('u','w')),'only original full-history circulation input changes');check(original['control']==point['control'],'original nonlinear control identity');case=dict(control=point['control'],epsilon=point['epsilon'],sign=point['sign'],original_control_initial=initial_ref,steps=[]);report['cases'].append(case)
  if point['control']==1.001:
   cached=next(c for c in trajectory['cases'] if c['control']==1.001)['coarse'];before=read(json.loads(checked(cached[0]['native']).read_text())['initial']);check(before.keys()==old.keys() and all(np.array_equal(before[n],old[n]) for n in old),'cached positive trajectory has exact original176field input')
   for row in cached:
    audit=json.loads(checked(row['audit']).read_text());check(audit['complete_native_capped_primal_verified'],'cached same-map positive physical interval');case['steps'].append(dict(row,reused=True))
   continue
  previous=initial_ref
  for number in (1,2,3):
   model,prepared,settings=preparations['startup' if number==1 else 'subsequent'];label='case-'+str(index)+'-interval-'+str(number);current=restore(previous,prepared.pack(model.state),report['carry_schema']);incoming_ref,schema=snapshot(OUT/(label+'-initial.npz'),current);incoming=read(incoming_ref);expected=read(previous);check(schema==report['carry_schema'] and incoming.keys()==expected.keys() and all(np.array_equal(incoming[n],expected[n]) for n in expected),'exact176field nonlinear trajectory transfer');check(float(incoming['time'])==(number-1)*s['dt_mom'],'exact incoming physical time');prepared.install(current,model.state);q=np.asarray(policy['transport_generator'](model.state));report['operator_evaluations']+=1;p=OUT/(label+'-incoming-generator.npz');np.savez_compressed(p,generator=q);report.update(stage='native-'+label,native_evaluations=report['native_evaluations']+1);save();check(report['native_evaluations']<=9,'nine missing ordinary interval cap');final,_=prepared.step(current);jax.block_until_ready(final);endpoint,schema=snapshot(OUT/(label+'-endpoint.npz'),final);value=read(endpoint);stats={n:float(value['research_capped_'+n]) for n in ('root_residual','RK_status','RK_accepted','RK_rejected','minimum_stage_energy')};raw=dict(status='measured',producer=ref(__file__),specification=ref(SP),control=point['control'],epsilon=point['epsilon'],sign=point['sign'],interval=number,settings=settings,carry_schema=report['carry_schema'],initial=incoming_ref,endpoint=endpoint,transport_generator=ref(p),component_statistics=stats,native_evaluations=1,AD_calls=0);cp=OUT/(label+'-report.json');cp.write_text(json.dumps(raw,indent=2)+'\n');entry=dict(interval=number,native=ref(cp),initial=incoming_ref,endpoint=endpoint);case['steps'].append(entry);save();prepared.check_status(final);check(schema==report['carry_schema'] and all(np.isfinite(v).all() for v in value.values()) and stats['root_residual']<=1e-13 and stats['RK_status']==0 and stats['minimum_stage_energy']>=0 and np.all(value['research_background_energy']>=0) and np.all(value['tke'][2:-2,2:-2,:,int(value['tau'])]>=0),'original native root/RK/strict physical stores');check(float(value['time'])==number*s['dt_mom'],'same exact physical horizon');asp=OUT/(label+'-audit-specification.json');audit_spec=dict(audit_template,native=ref(cp),question='Does the original signed circulation point satisfy all unchanged physical criteria through the first active funding constraint?');asp.write_text(json.dumps(audit_spec,indent=2)+'\n');ao=OUT/(label+'-audit');report.update(stage='independent-'+label,reference_RK45_integrations=report.get('reference_RK45_integrations',0)+1);save();completed=subprocess.run([sys.executable,checked(audit_spec['producer']),str(asp),str(ao)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);(OUT/(label+'-audit.log')).write_text(completed.stdout);audit=json.loads((ao/'result.json').read_text());entry.update(audit=ref(ao/'result.json'),audit_specification=ref(asp));save();check(completed.returncode==0 and audit['complete_native_capped_primal_verified'],'original independent signed physical interval criteria');entry.update(mixing_work_J=audit['mixing_work_J'],background_limited_columns=audit['background_limited_columns'],minimum_funding_fraction=audit['background_factor_minimum']);previous=endpoint;save()
 check(report['native_evaluations']==report['operator_evaluations']==report['reference_RK45_integrations']==9 and report['AD_calls']==0,'nine missing ordinary/operator/audit calls only');report.update(status='measured',stage='complete',scope='Four original signed circulation trajectories at±.001and±.0003through2.63671875sunder V19source/probe7. Only initial control arrays reused from old map; every missing endpoint freshly computed,accepted positive whole trajectory reused. All176history fields exact,all original independent physical gates pass. Saved cumulative FD/Taylor/useful verification remains separate; no reverse/spatial/other-control or adoption claim.');save()
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_evaluations','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
