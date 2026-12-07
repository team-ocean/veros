"""Full native64to128spatial comparison with complete state captures."""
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
from native_spatial_continuity_probe_v2 import install
from native_spatial_full_simulation_v1 import simulation
from veros.core import utilities
B=Path(__file__).resolve().parent;SP=B/'native-source-horizon-spatial-v2-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-source-horizon-spatial-v2-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',checks=[],native_evaluations=0,operator_evaluations=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.),cases=[])
def ref(p):p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name

report.update(producer=ref(__file__),specification=ref(SP));save()
try:
 checked(SPEC['producer']);changed=json.loads(checked(SPEC['dimension_change']).read_text())
 for item in changed['changes']:
  parent=checked(item['parent']).read_text();actual=checked(item['derived']).read_text()
  for pair in item['replacements']:parent=parent.replace(pair['original'],pair['replacement'])
  check(actual==parent,'only declared dimension/import/scope changes')
 for item in SPEC['sources']:checked(item)
 trajectory=json.loads(checked(SPEC['accepted64']).read_text());saved=json.loads(checked(SPEC['accepted64_saved']).read_text());check(saved['paired_time_screen_passed'] and saved['complete_paired_time_physical_reconstruction_verified'],'accepted changed-source64physical trajectories');rows={c['control']:c['coarse'] for c in trajectory['cases']};baseline=json.loads(checked(rows[1.][0]['native']).read_text());s=dict(baseline['settings'],AB_eps=.1);source=json.loads(checked(SPEC['source_specification']).read_text());origin=json.loads(checked(source['native_configuration']).read_text());a=read(origin['cases'][0]['initial']);base=read(source['unperturbed_initial'])
 for item,names in [(source['fixture_helper'],{'fixture','stratification'}),(SPEC['carry_helper'],{'snapshot','restore'})]:
  p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 policy=install();report.update(carry_schema=baseline['carry_schema'],policy={n:v for n,v in policy.items() if not callable(v)},provenance=collect(dict(setup='native_source_horizon_spatial_v1',device='cpu'),source_directory=OUT/'sources'))
 for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==trajectory['provenance'][name],'same runtime '+name)
 def create(nx,control,epsilon):
  data=fixture(a,base,nx,control,s);initial=dict(temp=data['temp'],salt=data['salt'],u=data['u'],w=data['w'],tke=data['energy'],bank=data['bank'],forcing=data['forcing']);model=simulation(initial=initial,dt_seconds=s['dt_mom'])
  with model.state.settings.unlock():model.state.settings.AB_eps=epsilon
  prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);settings=dict(model.state.settings.items());check(all(v==s[n] for n,v in settings.items() if n not in ('nx','AB_eps')) and settings['nx']==nx and settings['AB_eps']==epsilon,'only declared grid extent and original startup settings differ');return model,prepared,settings
 retained=json.loads(checked(SPEC['dimension_replay']).read_text());check(retained['status']=='measured','previous64dimension replay measured');replay=retained['dimension_replay'];oldraw=json.loads(checked(replay['accepted']).read_text());check(all(np.array_equal(read(replay['initial'])[n],read(oldraw['initial'])[n]) for n in read(oldraw['initial'])) and all(np.array_equal(read(replay['endpoint'])[n],read(oldraw['endpoint'])[n]) for n in read(oldraw['endpoint'])),'exact176field64dimension replay retained');report['dimension_replay']=replay
 preparations={phase:create(128,1.,epsilon) for phase,epsilon in [('startup',-.5),('subsequent',.1)]};report['settings_by_phase']={n:v[2] for n,v in preparations.items()};audit_template=json.loads(checked(SPEC['audit_template']).read_text());audit_template.update(producer=SPEC['audit_producer'],primary_specification=ref(SP),change='Only actual grid extent128. Independent same-equation reference has dimension guards generalized; original source,CN,root,moment,energy,tracer,pressure,continuity,volume and .01Jwork criteria unchanged.');audit_template['sources'] += [SPEC['reference']]
 for control in SPEC['controls']:
  case=dict(control=control,coarse=rows[control],fine=[]);report['cases'].append(case);model,prepared,settings=preparations['startup'];current=prepared.pack(model.state)
  if control!=1.:
   controlled_model,_,_=create(128,control,-.5);v=controlled_model.state.variables;current=prepared.replace_variables(current,u=v.u,w=v.w)
  initial_ref,schema=snapshot(OUT/('control-'+str(control)+'-initial.npz'),current);incoming=read(initial_ref);fine_raw=json.loads(checked(rows[control][0]['native']).read_text());fine=read(fine_raw['initial']);tau=int(incoming['tau']);r=(slice(2,-2),slice(2,-2));eps=np.longdouble(np.finfo(float).eps);invariants={}
  check(schema==report['carry_schema'] and len(incoming)==176 and len(fine)==176,'same176field schema on both grids')
  for point,label in [(incoming,'fine'),(fine,'coarse')]:
   area=point['area_t'][r].astype(np.longdouble);h=point['dzt'].astype(np.longdouble);width=point['dzw'].astype(np.longdouble).copy();width[-1]/=2;tt=int(point['tau']);u=point['u'][r][...,tt].astype(np.longdouble);background=np.asarray(fixture(a,base,point['maskT'][r].shape[0],control,s)['u_background'],dtype=np.longdouble);vol=area[...,None]*h;wv=area[...,None]*width;invariants[label]=dict(domain_area=float(np.sum(area)),domain_length=float(np.sum(point['dxt'][2:-2].astype(np.longdouble))),energy=float(np.sum(point['tke'][r][...,tt].astype(np.longdouble)*wv)),bank=float(np.sum(point['research_background_energy'][r].astype(np.longdouble)*wv)),mode_KE=float(np.sum((u-background)**2*vol)),temp=float(np.sum(point['temp'][r][...,tt].astype(np.longdouble)*vol)),salt=float(np.sum(point['salt'][r][...,tt].astype(np.longdouble)*vol)))
  check(all(abs(np.longdouble(invariants['coarse'][n])-np.longdouble(invariants['fine'][n]))<=500*eps*max(1,abs(np.longdouble(invariants['fine'][n]))) for n in invariants['fine']),'fixed domain,total energy,bank,mode kinetic energy and tracer inventories across grids');check(np.array_equal(incoming['u'][r][::2],fine['u'][r]),'unchanged circulation sampled at identical faces');fine_energy=incoming['tke'][r];coarse_energy=fine['tke'][r];averaged=.5*(fine_energy[::2]+np.roll(fine_energy,1,axis=0)[::2]);check(np.allclose(coarse_energy,averaged,rtol=500*eps,atol=0) and np.all(coarse_energy[:,:,1]==0),'same smooth cell-average energy including exact empty level');case['initial_invariants']=invariants
  for number in (1,2,3):
   model,prepared,settings=preparations['startup' if number==1 else 'subsequent']
   if number>1:current=restore(case['fine'][-1]['endpoint'],prepared.pack(model.state),report['carry_schema'])
   label=('baseline' if control==1. else 'useful')+'-128-'+str(number);initial_ref,schema=snapshot(OUT/(label+'-initial.npz'),current);incoming=read(initial_ref)
   if number>1:
    prior=read(case['fine'][-1]['endpoint']);check(incoming.keys()==prior.keys() and all(np.array_equal(incoming[n],prior[n]) for n in prior),'exact176field nonlinear history transfer')
   check(float(incoming['time'])==(number-1)*s['dt_mom'],'same original physical clock');prepared.install(current,model.state);operator=np.asarray(policy['transport_generator'](model.state));report['operator_evaluations']+=1;p=OUT/(label+'-incoming-generator.npz');np.savez_compressed(p,generator=operator);report.update(stage='native-'+label,native_evaluations=report['native_evaluations']+1);save();check(report['native_evaluations']<=6,'six missing128interval cap');final,_=prepared.step(current);jax.block_until_ready(final);endpoint_ref,schema=snapshot(OUT/(label+'-endpoint.npz'),final);point=read(endpoint_ref);stats={n:float(point['research_capped_'+n]) for n in ('root_residual','RK_status','RK_accepted','RK_rejected','minimum_stage_energy')};raw=dict(status='measured',producer=ref(__file__),specification=ref(SP),control=control,nx=128,interval=number,settings=settings,carry_schema=report['carry_schema'],initial=initial_ref,endpoint=endpoint_ref,transport_generator=ref(p),component_statistics=stats,native_evaluations=1,AD_calls=0);cp=OUT/(label+'-report.json');cp.write_text(json.dumps(raw,indent=2)+'\n');entry=dict(interval=number,native=ref(cp),initial=initial_ref,endpoint=endpoint_ref);case['fine'].append(entry);save();prepared.check_status(final);check(schema==report['carry_schema'] and all(np.isfinite(v).all() for v in point.values()) and stats['root_residual']<=1e-13 and stats['RK_status']==0 and stats['minimum_stage_energy']>=0 and np.all(point['research_background_energy']>=0) and np.all(point['tke'][2:-2,2:-2,:,int(point['tau'])]>=0),'original root,RK and strict nonnegative stores');asp=OUT/(label+'-audit-specification.json');asp.write_text(json.dumps(dict(audit_template,native=ref(cp)),indent=2)+'\n');ao=OUT/(label+'-audit');report.update(stage='independent-'+label,reference_RK45_integrations=report.get('reference_RK45_integrations',0)+1);save();completed=subprocess.run([sys.executable,checked(audit_template['producer']),str(asp),str(ao)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);(OUT/(label+'-audit.log')).write_text(completed.stdout);audit=json.loads((ao/'result.json').read_text());entry.update(audit=ref(ao/'result.json'),audit_specification=ref(asp));save();check(completed.returncode==0 and audit['complete_native_capped_primal_verified'],'unchanged independently reconstructed full physical interval');entry.update(mixing_work_J=audit['mixing_work_J'],background_limited_columns=audit['background_limited_columns'],minimum_funding_fraction=audit['background_factor_minimum']);save()
  check(float(point['time'])==SPEC['horizon_seconds'],'same horizon on both grids')
 def total(entries):return sum(np.longdouble(json.loads(checked(v['audit']).read_text())['mixing_work_J']) for v in entries)
 effects={resolution:float(total(report['cases'][1][resolution])-total(report['cases'][0][resolution])) for resolution in ('coarse','fine')};shift=effects['fine']-effects['coarse'];allowance=12*SPEC['point_work_J'];limit=SPEC['effect_shift_limit_J'];passed=abs(shift)+allowance<=limit;failed=abs(shift)-allowance>limit;check(passed or failed,'spatial decision separated from original point-work precision');check(report['native_evaluations']==6 and report['operator_evaluations']==report['reference_RK45_integrations']==6 and report['AD_calls']==0,'six new128ordinary/operator/audit requests only');report.update(status='measured',stage='complete',coarse_effect_J=effects['coarse'],fine_effect_J=effects['fine'],effect_shift_J=shift,point_precision_allowance_J=allowance,original_effect_shift_limit_J=limit,paired_spatial_screen_passed=passed,scope='Full native64to128fixed-domain original-control comparison through3H/first funding limit. Six new128intervals independently physically audited,six accepted64intervals reused,previous176field64bitwise replay preserved. All arithmetic unchanged from dimension-only extension. Original35.857603Jbudget and12x.01Jdecision separation. Original32to64failure retained. Paired screen only,no continuum,other-control,longer-time,inference or adoption claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_evaluations','effect_shift_J','paired_spatial_screen_passed','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
