"""One missing native meridional-control point with an independent physical audit."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import ast,hashlib,json,time,traceback,zipfile,subprocess,sys
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from meridional_native_probe_v1 import install
from meridional_native_simulation_v1 import simulation
B=Path(__file__).resolve().parent;SP=B/'native-meridional-control-row-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-meridional-control-row-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],native_evaluations=0,operator_evaluations=0,reference_RK45_integrations=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.),cases=[])
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def load(v):return json.loads(checked(v).read_text())
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name
try:
 checked(SPEC['producer'])
 for v in SPEC['sources']:checked(v)
 for item in SPEC['dimension_changes']:
  old=checked(item['parent']).read_text()
  for a,b in item['replacements']:old=old.replace(a,b)
  check(old==checked(item['derived']).read_text(),'only declared dimension/import/scope changes')
 p=checked(SPEC['carry_helper']);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='snapshot'];assert len(nodes)==1;exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 reference=load(SPEC['reference']);check(reference['meridional_control_reference_screen_passed'],'accepted independent finer reference')
 source_spec=load(SPEC['parent_specification']);r=(slice(2,-2),slice(2,-2));policy=install();work=[]
 for i,solution in enumerate(reference['solutions']):
  a=read(solution['input']);sol=read(solution['fields']);coarse=load(reference['coarse_positive']['native']);s=dict(coarse['settings'],ny=4);t=int(a['tau']);initial={n:a[n][2:-2,2,:,t] for n in ('temp','salt','u','w')};initial.update(tke=a['tke'][2:-2,2,:,t],bank=a['research_background_energy'][2:-2,2],forcing={n:a['forc_'+n+'_surface'][2:-2,2] for n in ('temp','salt')})
  report.update(stage='native-setup-'+str(solution['control']));save();model=simulation(initial=initial,dt_seconds=s['dt_mom'])
  with model.state.settings.unlock():model.state.settings.AB_eps=s['AB_eps']
  prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);before=prepared.pack(model.state)
  check(dict(model.state.settings.items())==s,'only native meridional dimension setting differs')
  geometry=('maskT','maskW','maskU','maskV','dxt','dyt','dzt','dzw','zt','cost','cosu')
  differences={n:float(np.max(abs(np.asarray(getattr(before.variables,n))-a[n]))) for n in geometry};report['geometry_maximum_differences']=differences;save();check(all(np.array_equal(np.asarray(getattr(before.variables,n)),a[n]) for n in geometry),'native generated geometry exactly matches finer reference')
  replacements={n:jnp.asarray(value) for n,value in a.items() if n not in geometry};before=prepared.replace_variables(before,**replacements)
  input_ref,schema=snapshot(OUT/('case-'+str(i)+'-initial.npz'),before);incoming=read(input_ref);check(len(incoming)==176 and all(np.array_equal(incoming[n],value) for n,value in a.items()),'all retained reference input arrays match complete176fieldnativeinput')
  check(incoming['research_capped_transport'].shape==(1024,1024) and incoming['research_capped_trace'].shape==(512,6),'energy-node dimension changes and RKtrial cap remains512')
  prepared.install(before,model.state);q=np.asarray(policy['transport_generator'](model.state));report['operator_evaluations']+=1;op=OUT/('case-'+str(i)+'-operator.npz');np.savez_compressed(op,generator=q)
  report.update(stage='native-interval-'+str(solution['control']));report['native_evaluations']+=1;check(report['native_evaluations']<=1,'only one missing native interval');final,_=prepared.step(before);jax.block_until_ready(final);endpoint,eschema=snapshot(OUT/('case-'+str(i)+'-endpoint.npz'),final);point=read(endpoint)
  stats={n:float(point['research_capped_'+n]) for n in ('root_residual','RK_status','RK_accepted','RK_rejected','minimum_stage_energy')};raw=dict(status='measured',producer=ref(__file__),specification=ref(SP),case='meridional_sine_Ny4_v1',control=solution['control'],interval=1,settings=s,carry_schema=schema,initial=input_ref,endpoint=endpoint,transport_generator=ref(op),component_statistics=stats,native_evaluations=1,AD_calls=0)
  rp=OUT/('case-'+str(i)+'-report.json');rp.write_text(json.dumps(raw,indent=2)+'\n');case=dict(control=solution['control'],native=ref(rp));report['cases'].append(case);save();prepared.check_status(final)
  check(eschema==schema and all(np.isfinite(v).all() for v in point.values()) and stats['root_residual']<=1e-13 and stats['RK_status']==0 and stats['minimum_stage_energy']>=0 and np.all(point['research_background_energy']>=0) and np.all(point['tke'][r][...,int(point['tau'])]>=0),'original native root,RK and strict energy-store criteria')
  asp=load(SPEC['audit_template']);asp.update(producer=SPEC['audit_producer'],primary_specification=ref(SP),native=ref(rp),question='Does the complete four-row native interval satisfy every original physical criterion?');ap=OUT/('case-'+str(i)+'-audit-specification.json');ap.write_text(json.dumps(asp,indent=2)+'\n');ao=OUT/('case-'+str(i)+'-audit');report.update(stage='independent-physical-audit-'+str(solution['control']));report['reference_RK45_integrations']+=1;save()
  completed=subprocess.run([sys.executable,checked(SPEC['audit_producer']),str(ap),str(ao)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);(OUT/('case-'+str(i)+'-audit.log')).write_text(completed.stdout);audit=json.loads((ao/'result.json').read_text());case.update(audit=ref(ao/'result.json'),audit_specification=ref(ap));save();check(completed.returncode==0 and audit['complete_native_capped_primal_verified'],'all original fullnative independent physical gates')
  width=incoming['dzw'].astype(L).copy();width[-1]/=2;value=L(s['rho_0'])*L(s['dt_mom'])*np.sum(point['kappaM'][r][...,:3].astype(L)*point['research_capped_nmid'][r][...,:3].astype(L)*incoming['area_t'][r][...,None].astype(L)*width[:3]);reference_value=L(s['rho_0'])*L(s['dt_mom'])*np.sum(sol['k'][...,:3].astype(L)*sol['nmid'][...,:3].astype(L)*L(3125)*L(50000)*width[:3]);case.update(work_J=float(value),retained_reference_work_difference_J=float(value-reference_value));save();check(abs(value-reference_value)<=L('.01'),'original .01Jnative versus retained finer scalar root');work.append(value)
  if i==0:
   report['provenance']=collect(dict(setup='native_meridional_control_row_v1',device='cpu'),source_directory=OUT/'sources');parent=load(SPEC['runtime_parent'])
   for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==parent['provenance'][name],'same original runtime '+name)
 accepted=load(SPEC['accepted_native_pair']);check(accepted['native_meridional_four_row_pair_verified'],'reuse physically accepted complete native finer baseline');baseline=accepted['cases'][0];base_raw=load(baseline['native']);base_audit=load(baseline['audit']);base_initial,base_endpoint=read(base_raw['initial']),read(base_raw['endpoint']);check(base_audit['complete_native_capped_primal_verified'] and base_raw['control']==1.,'accepted finer native baseline audit and control');check(all(np.array_equal(incoming[n],base_initial[n]) for n in incoming if n not in ('v','w')),'complete native baseline fields fixed outside meridional input');baseline_work=L(s['rho_0'])*L(s['dt_mom'])*np.sum(base_endpoint['kappaM'][r][...,:3].astype(L)*base_endpoint['research_capped_nmid'][r][...,:3].astype(L)*base_initial['area_t'][r][...,None].astype(L)*width[:3]);check(abs(baseline_work-L(base_audit['mixing_work_J']))<=L('.01'),'retained complete native baseline work')
 effect=work[0]-baseline_work;shift=effect-L(reference['coarse_effect_J']);error=effect-L(reference['fine_effect_J']);check(abs(error)<=L('.04'),'native meridional paired response agrees with retained reference precision');check(abs(shift)+L('.04')<=L(SPEC['effect_budget_J']),'native meridional control passes frozen1percentnumerical useful-effect budget');check(report['native_evaluations']==report['operator_evaluations']==report['reference_RK45_integrations']==1 and report['AD_calls']==0,'one missing native point and independent physical audit only');report.update(status='verified',stage='complete',native_meridional_control_four_row_screen_verified=True,native_effect_J=float(effect),native_shift_from_coarse_J=float(shift),reference_effect_difference_J=float(error),effect_budget_J=SPEC['effect_budget_J'],reused_native_baseline=baseline,scope='One missing complete64x4x4positive meridional-amplitude point and original physical audit,with accepted finer baseline reused. OneHprescribed sine continuation; control-specific paired response budget passes. No finer derivative transfer,continuum bound,longer horizon,inference or physical-adoption claim.')

except Exception:report.update(status='failed',error=traceback.format_exc())
finally:report.update(producer=ref(__file__),specification=ref(SP));save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_evaluations','native_meridional_control_four_row_screen_verified','native_effect_J','native_shift_from_coarse_J','seconds','error')}))
if report['status']!='verified':raise SystemExit(1)
