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
B=Path(__file__).resolve().parent;SP=B/'native-source-postlimit-time-v2-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-source-postlimit-time-v2-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',checks=[],native_evaluations=0,operator_evaluations=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.),cases=[])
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
 first=json.loads(checked(SPEC['accepted_first_time']).read_text());first_saved=json.loads(checked(SPEC['accepted_first_saved']).read_text());check(first['status']=='measured' and first_saved['complete_paired_time_physical_reconstruction_verified'] and first_saved['paired_time_screen_passed'],'matched changed-source/continuity first-time physical prerequisite');baseline=json.loads(checked(first['cases'][0]['coarse'][0]['native']).read_text());s=dict(baseline['settings'],AB_eps=.1);source=json.loads(checked(SPEC['source_specification']).read_text());origin=json.loads(checked(source['native_configuration']).read_text());a=read(origin['cases'][0]['initial']);base=read(source['unperturbed_initial'])
 for item,names in [(source['fixture_helper'],{'fixture','stratification'}),(SPEC['carry_helper'],{'snapshot','restore'})]:
  p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 data=fixture(a,base,64,1.,s);initial=dict(temp=data['temp'],salt=data['salt'],u=data['u'],w=data['w'],tke=data['energy'],bank=data['bank'],forcing=data['forcing']);policy=install();preparations={};report.update(carry_schema=baseline['carry_schema'],policy={n:v for n,v in policy.items() if not callable(v)},provenance=collect(dict(setup='native_source_continuity_horizon_time_v1',device='cpu'),source_directory=OUT/'sources'))
 for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==first['provenance'][name],'same runtime '+name)
 for resolution,dt in [('fine',s['dt_mom']/2)]:
  model=simulation(initial=initial,dt_seconds=dt);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);settings=dict(model.state.settings.items());check(all(value==s[n] for n,value in settings.items() if n not in ('dt_mom','dt_tracer','runlen')) and settings['dt_mom']==settings['dt_tracer']==dt,'only declared timestep in subsequent-stage preparation');preparations[resolution]=(model,prepared,settings)
 report['settings_by_resolution']={name:value[2] for name,value in preparations.items()};audit_template=json.loads(checked(SPEC['audit_template']).read_text());audit_template.update(producer=SPEC['audit_producer'],primary_specification=ref(SP),change='Matched V19viscosity-following source/probe7compensated continuity. Original independent NumPy evolving-source/tight-bank reference and all physical criteria.');audit_template['sources'] += [SPEC['reference']]
 post=json.loads(checked(SPEC['postlimit_physical']).read_text());check(post['postlimit_original_signed_physical_trajectories_verified'],'same-map fourth coarse endpoints physically verified')
 for old_case in first['cases']:
  post_case=next(c for c in post['cases'] if c['control']==old_case['control']);case=dict(control=old_case['control'],coarse=old_case['coarse']+post_case['steps'],fine=[]);report['cases'].append(case)
  for resolution,total_intervals in [('fine',8)]:
   entries=case[resolution]
   for row in old_case[resolution]:
    raw=json.loads(checked(row['native']).read_text());audit=json.loads(checked(row['audit']).read_text());check(audit['complete_native_capped_primal_verified'] and raw['control']==case['control'],'same-map independently verified prefix reused');entries.append(dict(row,reused=True))
   model,prepared,settings=preparations[resolution];dt=settings['dt_mom']
   for number in range(len(entries)+1,total_intervals+1):
    label=('baseline' if case['control']==1. else 'useful')+'-'+resolution+'-'+str(number);previous=json.loads(checked(entries[-1]['native']).read_text());current=restore(previous['endpoint'],prepared.pack(model.state),report['carry_schema']);initial_ref,schema=snapshot(OUT/(label+'-initial.npz'),current);incoming=read(initial_ref);old=read(previous['endpoint']);check(schema==report['carry_schema'] and incoming.keys()==old.keys() and all(np.array_equal(incoming[n],old[n]) for n in old),'exact176field nonlinear history transfer');check(float(incoming['time'])==(number-1)*dt,'exact physical clock');prepared.install(current,model.state);operator=np.asarray(policy['transport_generator'](model.state));report['operator_evaluations']+=1;p=OUT/(label+'-incoming-generator.npz');np.savez_compressed(p,generator=operator);report.update(stage='native-'+label,native_evaluations=report['native_evaluations']+1);save();check(report['native_evaluations']<=4,'four missing half-step interval cap');final,_=prepared.step(current);jax.block_until_ready(final);endpoint,schema=snapshot(OUT/(label+'-endpoint.npz'),final);point=read(endpoint);stats={n:float(point['research_capped_'+n]) for n in ('root_residual','RK_status','RK_accepted','RK_rejected','minimum_stage_energy')};raw=dict(status='measured',producer=ref(__file__),specification=ref(SP),control=case['control'],resolution=resolution,interval=number,settings=settings,carry_schema=report['carry_schema'],initial=initial_ref,endpoint=endpoint,transport_generator=ref(p),component_statistics=stats,native_evaluations=1,AD_calls=0);cp=OUT/(label+'-report.json');cp.write_text(json.dumps(raw,indent=2)+'\n');entry=dict(interval=number,native=ref(cp),initial=initial_ref,endpoint=endpoint);entries.append(entry);save();prepared.check_status(final);check(schema==report['carry_schema'] and all(np.isfinite(v).all() for v in point.values()) and stats['root_residual']<=1e-13 and stats['RK_status']==0 and stats['minimum_stage_energy']>=0 and np.all(point['research_background_energy']>=0) and np.all(point['tke'][2:-2,2:-2,:,int(point['tau'])]>=0),'original native root/RK/strict physical stores');check(float(point['time'])==number*dt,'exact endpoint clock');asp=OUT/(label+'-audit-specification.json');audit_spec=dict(audit_template,native=ref(cp),question='Does this source-plus-continuity interval retain every original physical gate through the first limiting debit?');asp.write_text(json.dumps(audit_spec,indent=2)+'\n');ao=OUT/(label+'-audit');report.update(stage='independent-'+label,reference_RK45_integrations=report.get('reference_RK45_integrations',0)+1);save();completed=subprocess.run([sys.executable,checked(audit_spec['producer']),str(asp),str(ao)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);(OUT/(label+'-audit.log')).write_text(completed.stdout);audit=json.loads((ao/'result.json').read_text());entry.update(audit=ref(ao/'result.json'),audit_specification=ref(asp));save();check(completed.returncode==0 and audit['complete_native_capped_primal_verified'],'original independent source/CN/root/moment/bank/tracer/pressure/continuity/work gates');entry.update(mixing_work_J=audit['mixing_work_J'],background_limited_columns=audit['background_limited_columns'],minimum_funding_fraction=audit['background_factor_minimum'],minimum_physical_background=audit['minimum_physical_background']);save()
   check(float(read(endpoint)['time'])==SPEC['horizon_seconds'],'same exact physical horizon')
 check(report['native_evaluations']==report['operator_evaluations']==report['reference_RK45_integrations']==4 and report['AD_calls']==0,'four new half-step ordinary/operator/audit requests only')
 def total(entries):return sum(np.longdouble(json.loads(checked(v['audit']).read_text())['mixing_work_J']) for v in entries)
 effects={resolution:float(total(report['cases'][1][resolution])-total(report['cases'][0][resolution])) for resolution in ('coarse','fine')};shift=effects['fine']-effects['coarse'];report.update(status='measured',stage='complete',coarse_effect_J=effects['coarse'],fine_effect_J=effects['fine'],effect_shift_J=shift,original_effect_shift_limit_J=SPEC['effect_shift_limit_J'],paired_time_screen_passed=abs(shift)<=SPEC['effect_shift_limit_J'],scope='Same frozen V19source/probe7map at original controls1and1.001through4H=3.515625s. Four accepted coarse intervals per control and six accepted half-step prefixes reused; only two missing half-steps per control are new,with independent original physical audits and exact176fieldcarry. Original frozen35.8576027387391Jeffect budget. Paired time screen only; no continuum,extended spatial,inference or adoption claim. All original failures retained.');save()
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_evaluations','effect_shift_J','paired_time_screen_passed','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
