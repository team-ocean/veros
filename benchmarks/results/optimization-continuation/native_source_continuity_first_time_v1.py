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
B=Path(__file__).resolve().parent;SP=B/'native-source-continuity-first-time-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-source-continuity-first-time-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',checks=[],native_evaluations=0,operator_evaluations=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.),cases=[])
def ref(p):p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name

report.update(producer=ref(__file__),specification=ref(SP));save()
try:
 checked(SPEC['producer']);baseline=json.loads(checked(SPEC['native_primal']).read_text());new_primal=json.loads(checked(SPEC['new_primal']).read_text());check(new_primal['native_source_compensated_continuity_half_physically_verified'],'new source-time baseline physically verified');source=json.loads(checked(SPEC['source_specification']).read_text());original=json.loads(checked(source['native_configuration']).read_text());a=read(original['cases'][0]['initial']);base=read(source['unperturbed_initial']);s=dict(baseline['settings'],AB_eps=.1)
 for item in SPEC['sources']:checked(item)
 for item,names in [(source['fixture_helper'],{'fixture','stratification'}),(SPEC['carry_helper'],{'snapshot','restore'})]:
  p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 data=fixture(a,base,64,1.,s);initial=dict(temp=data['temp'],salt=data['salt'],u=data['u'],w=data['w'],tke=data['energy'],bank=data['bank'],forcing=data['forcing']);policy=install();report['carry_schema']=baseline['carry_schema'];report['policy']={n:v for n,v in policy.items() if not callable(v)};report['provenance']=collect(dict(setup='native_capped_startup_time_v1',device='cpu'),source_directory=OUT/'sources')
 for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==new_primal['provenance'][name],'same runtime '+name)
 check(json.loads(checked(SPEC['oracle_calibration']).read_text())['status']=='verified','current-state oracle already calibrated')
 original_time=json.loads(checked(SPEC['original_time_verification']).read_text());check(original_time['status']=='verified' and not original_time['paired_time_screen_passed'],'original time failure retained');baseline_audit=json.loads(checked(SPEC['baseline_audit']).read_text());check(baseline_audit['status']=='verified' and baseline_audit['complete_native_capped_primal_verified'],'changed complete native baseline physically verified before new calls')
 audit_template=json.loads(checked(SPEC['audit_template']).read_text());audit_template.update(producer=SPEC['audit_producer'],primary_specification=ref(SP),change='Independent NumPy viscosity-following source and original physical criteria.');audit_template['sources'] += [SPEC['reference']]
 preparations={}
 for label,dt,epsilon in [('coarse-first',s['dt_mom'],-.5),('fine-first',s['dt_mom']/2,-.5),('fine-next',s['dt_mom']/2,s['AB_eps'])]:
  model=simulation(initial=initial,dt_seconds=dt)
  with model.state.settings.unlock():model.state.settings.AB_eps=epsilon
  settings=dict(model.state.settings.items());check(all(value==s[n] for n,value in settings.items() if n not in ('dt_mom','dt_tracer','runlen','AB_eps')),'only declared first-step method and timestep settings differ');check(settings['dt_mom']==settings['dt_tracer']==dt and settings['AB_eps']==epsilon,'exact declared temporal method');prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);preparations[label]=(model,prepared,settings)
 report['settings_by_stage']={label:v[2] for label,v in preparations.items()};save()
 def interval(current,stage,label,control,coarse_initial,previous_endpoint=None):
  model,prepared,settings=preparations[stage]
  initial_ref,schema=snapshot(OUT/(label+'-initial.npz'),current);check(schema==report['carry_schema'],'complete input schema');incoming=read(initial_ref)
  expected=read(previous_endpoint if previous_endpoint is not None else coarse_initial);check(all(np.array_equal(incoming[n],expected[n]) for n in expected),'all176 physical and history fields exact without reset')
  check(float(incoming['time'])==0. if stage.endswith('first') else float(incoming['time'])==s['dt_mom']/2,'startup method used only at initial physical time')
  prepared.install(current,model.state);operator=np.asarray(policy['transport_generator'](model.state));report['operator_evaluations']+=1;p=OUT/(label+'-incoming-generator.npz');np.savez_compressed(p,generator=operator);report.update(stage='native-'+label,native_evaluations=report['native_evaluations']+1);save();check(report['native_evaluations']<=SPEC['budget']['native_evaluations'],'five interval cap');final,_=prepared.step(current);jax.block_until_ready(final);endpoint_ref,schema=snapshot(OUT/(label+'-endpoint.npz'),final);prepared.check_status(final);point=read(endpoint_ref);check(schema==report['carry_schema'] and all(np.isfinite(point[n]).all() for n in point),'complete finite endpoint');stats={n:float(point['research_capped_'+n]) for n in ('root_residual','RK_status','RK_accepted','RK_rejected','minimum_stage_energy')};check(stats['root_residual']<=1e-13 and stats['RK_status']==0 and stats['minimum_stage_energy']>=0,'unchanged native root and RK criteria');child=dict(status='measured',producer=ref(__file__),specification=ref(SP),control=control,temporal_stage=stage,settings=settings,carry_schema=report['carry_schema'],initial=initial_ref,endpoint=endpoint_ref,transport_generator=ref(p),component_statistics=stats,native_evaluations=1,AD_calls=0);cp=OUT/(label+'-report.json');cp.write_text(json.dumps(child,indent=2)+'\n');entry=dict(native=ref(cp),initial=initial_ref,endpoint=endpoint_ref);report['pending_interval']=entry;save()
  audit_spec=dict(audit_template,native=ref(cp),question='Does this separately declared startup-method interval satisfy unchanged physical criteria?',temporal_method='Euler current tendency only at itt0 via exact AB weights1and0; original AB weighting thereafter. Original initial checkpoint preserved.');asp=OUT/(label+'-audit-specification.json');asp.write_text(json.dumps(audit_spec,indent=2)+'\n');ao=OUT/(label+'-audit');report.update(stage='independent-'+label);save();completed=subprocess.run([sys.executable,checked(audit_spec['producer']),str(asp),str(ao)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);(OUT/(label+'-audit.log')).write_text(completed.stdout);audit=json.loads((ao/'result.json').read_text());entry.update(audit=ref(ao/'result.json'),audit_specification=ref(asp));save();check(completed.returncode==0 and audit['status']=='verified','unchanged independent physical interval criteria');entry['mixing_work_J']=audit['mixing_work_J'];return final,entry
 for control,coarse in [(1.,baseline),(1.001,json.loads(checked(SPEC['coarse_useful_native']).read_text()))]:
  case=dict(control=control,coarse=[],fine=[]);report['cases'].append(case)
  model,prepared,_=preparations['coarse-first'];current=restore(baseline['initial'],prepared.pack(model.state),report['carry_schema'])
  if control==1.:
   _,entry=interval(current,'coarse-first','baseline-coarse',control,baseline['initial'])
  else:
   old_useful=read(coarse['initial']);current=prepared.replace_variables(current,u=jnp.asarray(old_useful['u']),w=jnp.asarray(old_useful['w']));_,entry=interval(current,'coarse-first','useful-coarse',control,coarse['initial'])
  case['coarse'].append(entry);save()
  model,prepared,_=preparations['fine-first'];current=restore(baseline['initial'],prepared.pack(model.state),report['carry_schema'])
  if control!=1.:
   old_useful=read(coarse['initial']);current=prepared.replace_variables(current,u=jnp.asarray(old_useful['u']),w=jnp.asarray(old_useful['w']))
  if control==1.:
   accepted=json.loads(checked(SPEC['accepted_half']).read_text());accepted_audit=json.loads(checked(SPEC['accepted_half_audit']).read_text());before=read(accepted['initial']);expected=read(baseline['initial']);check(accepted_audit['complete_native_capped_primal_verified'] and accepted['settings']==preparations['fine-first'][2] and before.keys()==expected.keys() and all(np.array_equal(before[n],expected[n]) for n in expected),'exact changed-kernel half-step reused');entry=dict(native=SPEC['accepted_half'],initial=accepted['initial'],endpoint=accepted['endpoint'],audit=SPEC['accepted_half_audit'],audit_specification=accepted_audit['specification'],mixing_work_J=accepted_audit['mixing_work_J'],reused=True)
  else:
   _,entry=interval(current,'fine-first','useful-fine0',control,coarse['initial'])
  case['fine'].append(entry);save()
  model,prepared,_=preparations['fine-next'];current=restore(entry['endpoint'],prepared.pack(model.state),report['carry_schema']);final,entry=interval(current,'fine-next',('baseline' if control==1. else 'useful')+'-fine1',control,coarse['initial'],entry['endpoint']);case['fine'].append(entry);save();check(float(final.variables.time)==SPEC['horizon_seconds'],'same horizon after exact numerical transfer')
 check(report['native_evaluations']==5 and report['operator_evaluations']==5 and report['AD_calls']==0,'five new native intervals and no derivatives')
 effects={resolution:float(sum(np.longdouble(v['mixing_work_J']) for v in report['cases'][1][resolution])-sum(np.longdouble(v['mixing_work_J']) for v in report['cases'][0][resolution])) for resolution in ('coarse','fine')};shift=effects['fine']-effects['coarse'];report.pop('pending_interval',None);report.update(status='measured',stage='complete',coarse_effect_J=effects['coarse'],fine_effect_J=effects['fine'],effect_shift_J=shift,original_effect_shift_limit_J=SPEC['effect_shift_limit_J'],paired_time_screen_passed=abs(shift)<=SPEC['effect_shift_limit_J'],original_failed_effect_shift_J=original_time['effect_shift_J'],scope='V19viscosity-following source plus compensated continuity/probe7, first original Hinterval only. Consistent Euler startup and original subsequent ABsetting. Exact accepted repaired baseline half-step reused; every other coarse/fine endpoint freshly computed under probe7. Five new intervals independently audited at original controls. All176state/history fields retained. Original fixed35.8576027387391Jpaired-effect budget. No whole3interval time,derivative,continuum or adoption claim. Earlier source/time/continuity failures retained.');save()
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_evaluations','coarse_effect_J','fine_effect_J','effect_shift_J','paired_time_screen_passed','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
