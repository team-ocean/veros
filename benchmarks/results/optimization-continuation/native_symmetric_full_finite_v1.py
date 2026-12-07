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
from native_midpoint_background_contribution_probe_v3 import install
from native_capped_full_simulation_v4 import simulation
from veros.core import utilities
B=Path(__file__).resolve().parent;SP=B/'native-symmetric-full-finite-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-symmetric-full-finite-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',checks=[],native_evaluations=0,operator_evaluations=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.),cases=[])
def ref(p):p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name

report.update(producer=ref(__file__),specification=ref(SP));save()
try:
 checked(SPEC['producer']);baseline=json.loads(checked(SPEC['native_primal']).read_text());audit=json.loads(checked(SPEC['staged_JVP_verification']).read_text());check(audit['symmetric_native_JVP_staged_checks_verified'],'saved symmetric native tangent and stage checks verified');source=json.loads(checked(SPEC['source_specification']).read_text());original=json.loads(checked(source['native_configuration']).read_text());a=read(original['cases'][0]['initial']);base=read(source['unperturbed_initial']);s=baseline['settings']
 for item in SPEC['sources']:checked(item)
 for item,names in [(source['fixture_helper'],{'fixture','stratification'}),(SPEC['carry_helper'],{'snapshot','restore'})]:
  p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 data=fixture(a,base,64,1.,s);initial=dict(temp=data['temp'],salt=data['salt'],u=data['u'],w=data['w'],tke=data['energy'],bank=data['bank'],forcing=data['forcing']);policy=install();model=simulation(initial=initial,dt_seconds=s['dt_mom']);
 with model.state.settings.unlock():model.state.settings.AB_eps=s['AB_eps']
 prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);report.update(settings=dict(model.state.settings.items()),carry_schema=baseline['carry_schema'],policy={n:v for n,v in policy.items() if not callable(v)},provenance=collect(dict(setup='native_capped_full_finite_v1',device='cpu'),source_directory=OUT/'sources'));check(report['settings']==s,'unchanged native physical settings');before=restore(baseline['initial'],prepared.pack(model.state),report['carry_schema']);old=read(baseline['initial'])
 for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==baseline['provenance'][name],'same runtime '+name)
 audit_template=json.loads(checked(SPEC['audit_template']).read_text())
 for index,(epsilon,sign) in enumerate(((.001,-1),(.0003,-1),(.0003,1))):
  control=1.+sign*epsilon;current_data=fixture(a,base,64,control,s);variables={}
  for name,mask in [('u',before.variables.maskU),('w',before.variables.maskW)]:
   v=jnp.zeros_like(getattr(before.variables,name));v=v.at[2:-2,2:-2].set(jnp.broadcast_to(jnp.asarray(current_data[name])[:,None,:,None],v[2:-2,2:-2].shape));variables[name]=utilities.enforce_boundaries(v,True)*mask[...,None]
  current=prepared.replace_variables(before,**variables);initial_ref,schema=snapshot(OUT/('case-'+str(index)+'-initial.npz'),current);check(schema==report['carry_schema'],'complete perturbed input schema');input_values=read(initial_ref);check(input_values.keys()==old.keys() and all(np.array_equal(input_values[n],old[n]) for n in old if n not in ('u','w')),'only original circulation histories change');prepared.install(current,model.state);operator=np.asarray(policy['transport_generator'](model.state));report['operator_evaluations']+=1;p=OUT/('case-'+str(index)+'-incoming-generator.npz');np.savez_compressed(p,generator=operator);operator_ref=ref(p);report.update(stage='native-finite-'+str(index),native_evaluations=report['native_evaluations']+1);save();check(report['native_evaluations']<=SPEC['budget']['native_evaluations'],'frozen native request budget');final,_=prepared.step(current);jax.block_until_ready(final);endpoint_ref,schema=snapshot(OUT/('case-'+str(index)+'-endpoint.npz'),final);check(schema==report['carry_schema'],'complete perturbed endpoint schema');prepared.check_status(final);v=read(endpoint_ref);ti=int(v['tau']);stats={n:float(v['research_capped_'+n]) for n in ('root_residual','RK_status','RK_accepted','RK_rejected','minimum_stage_energy')};child=dict(status='captured',producer=ref(__file__),specification=ref(SP),control=control,epsilon=epsilon,sign=sign,settings=report['settings'],carry_schema=report['carry_schema'],initial=initial_ref,endpoint=endpoint_ref,transport_generator=operator_ref,component_statistics=stats,native_evaluations=1,AD_calls=0);child_path=OUT/('case-'+str(index)+'-report.json');child_path.write_text(json.dumps(child,indent=2)+'\n');check(all(np.isfinite(v[n]).all() for n in v),'complete finite native perturbed carry');check(stats['root_residual']<=1e-13 and stats['RK_status']==0 and stats['minimum_stage_energy']>=0 and np.all(v['tke'][2:-2,2:-2,:,ti]>=0) and np.all(v['research_background_energy']>=0),'original native perturbed root/RK/positivity');child['status']='measured';child_path.write_text(json.dumps(child,indent=2)+'\n');audit_spec=dict(audit_template,native=ref(child_path));audit_sp=OUT/('case-'+str(index)+'-audit-specification.json');audit_sp.write_text(json.dumps(audit_spec,indent=2)+'\n');audit_out=OUT/('case-'+str(index)+'-audit');report.update(stage='independent-physical-'+str(index));save();completed=subprocess.run([sys.executable,checked(audit_spec['producer']),str(audit_sp),str(audit_out)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);(OUT/('case-'+str(index)+'-audit.log')).write_text(completed.stdout);physical=json.loads((audit_out/'result.json').read_text());report['cases'].append(dict(control=control,epsilon=epsilon,sign=sign,native=ref(child_path),physical_audit=ref(audit_out/'result.json'),audit_specification=ref(audit_sp)));save();check(completed.returncode==0 and physical['status']=='verified','independent original signed-point physical criteria')
 check(report['native_evaluations']==3 and report['operator_evaluations']==3 and report['AD_calls']==0,'three new original signed native perturbations');positive=SPEC['reused_positive'];check(json.loads(checked(positive['physical_audit']).read_text())['status']=='verified','accepted actual positive point reused');report['cases'].append(positive);report.update(status='measured',stage='complete',scope='Three new complete176-field symmetric native signed points and one reused accepted positive point at original radii/physical controls. Every point independently physically audited. Full-control FD/Taylor/prediction acceptance awaits saved verification; full reverse/replay remains separate.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_evaluations','operator_evaluations','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
