"""Complete native capped circulation tangent against an independent reference."""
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
B=Path(__file__).resolve().parent;SP=B/'native-source-continuity-half-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-source-continuity-half-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();L=np.longdouble;report=dict(status='running',stage='admission',checks=[],native_evaluations=0,AD_calls=0,control_AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.))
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
 checked(SPEC['producer']);check(json.loads(checked(SPEC['continuity_validation']).read_text())['compensated_face_prefix_saved_backends_verified'],'validated NumPy/JAX64saved continuity mechanism')
 for item in SPEC['sources']:checked(item)
 check(json.loads(checked(SPEC['mechanism']).read_text())['native_viscosity_production_moment_mechanism_verified'],'validated source-moment mechanism');baseline=json.loads(checked(SPEC['native_primal']).read_text());primary=json.loads(checked(baseline['specification']).read_text());source=json.loads(checked(primary['source_specification']).read_text());origin=json.loads(checked(source['native_configuration']).read_text());a=read(origin['cases'][0]['initial']);base=read(source['unperturbed_initial']);s=baseline['settings']
 for item,names in [(source['fixture_helper'],{'fixture','stratification'}),(primary['carry_helper'],{'snapshot','restore'})]:
  p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 data=fixture(a,base,64,1.,s);initial=dict(temp=data['temp'],salt=data['salt'],u=data['u'],w=data['w'],tke=data['energy'],bank=data['bank'],forcing=data['forcing']);policy=install();model=simulation(initial=initial,dt_seconds=s['dt_mom'])
 with model.state.settings.unlock():model.state.settings.AB_eps=s['AB_eps']
 prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);report.update(settings=dict(model.state.settings.items()),carry_schema=baseline['carry_schema'],policy={n:v for n,v in policy.items() if not callable(v)},provenance=collect(dict(setup='native_viscosity_source_primal_v1',device='cpu'),source_directory=OUT/'sources'));check(report['settings']==s,'all original physical/settings preserved')
 for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==json.loads(checked(SPEC['runtime_reference']).read_text())['provenance'][name],'same runtime '+name)
 current=restore(baseline['initial'],prepared.pack(model.state),report['carry_schema']);report['initial'],schema=snapshot(OUT/'initial.npz',current);old=read(baseline['initial']);actual=read(report['initial']);check(schema==report['carry_schema'] and actual.keys()==old.keys() and len(old)==176 and all(np.array_equal(actual[n],old[n]) for n in old),'exact176field original initial control/history');prepared.install(current,model.state);q=np.asarray(policy['transport_generator'](model.state));report['operator_evaluations']=1;p=OUT/'incoming-generator.npz';np.savez_compressed(p,generator=q);report.update(stage='source-recoupled-native-baseline',native_evaluations=1);save();final,_=prepared.step(current);jax.block_until_ready(final);report['endpoint'],schema=snapshot(OUT/'endpoint.npz',final);point=read(report['endpoint']);old_endpoint=read(baseline['endpoint']);report['changed_endpoint_fields']={name:float(np.max(abs(point[name].astype(L)-old_endpoint[name].astype(L)))) for name in point if not np.array_equal(point[name],old_endpoint[name])};stats={n:float(point['research_capped_'+n]) for n in ('root_residual','RK_status','RK_accepted','RK_rejected','minimum_stage_energy')};raw=dict(status='measured',producer=ref(__file__),specification=ref(SP),control=1.,settings=s,carry_schema=report['carry_schema'],initial=report['initial'],endpoint=report['endpoint'],transport_generator=ref(p),component_statistics=stats,native_evaluations=1,AD_calls=0);cp=OUT/'native-report.json';cp.write_text(json.dumps(raw,indent=2)+'\n');report.update(native=ref(cp),component_statistics=stats);save();prepared.check_status(final);check(schema==report['carry_schema'] and all(np.isfinite(v).all() for v in point.values()) and stats['root_residual']<=1e-13 and stats['RK_status']==0 and stats['minimum_stage_energy']>=0 and np.all(point['research_background_energy']>=0) and np.all(point['tke'][2:-2,2:-2,:,int(point['tau'])]>=0),'original native root/adaptive/strict store criteria');check(float(point['time'])==s['dt_mom'],'one exact original interval')
 audit_spec=json.loads(checked(SPEC['audit_template']).read_text());audit_spec.update(producer=SPEC['audit_producer'],native=ref(cp),primary_specification=ref(SP),question='Does the viscosity-following source recouple to native CNwork and all original physical equations?',change='Independent NumPy source stencil follows instantaneous viscosity using separately computed CNmidpoint velocities; all other reference and physical criteria retained.');audit_spec['sources'] += [SPEC['reference']];asp=OUT/'audit-specification.json';asp.write_text(json.dumps(audit_spec,indent=2)+'\n');ao=OUT/'audit';report.update(stage='independent-recoupled-native',reference_RK45_integrations=1);save();completed=subprocess.run([sys.executable,checked(audit_spec['producer']),str(asp),str(ao)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);(OUT/'audit.log').write_text(completed.stdout);audit_result=json.loads((ao/'result.json').read_text());report.update(physical_audit=ref(ao/'result.json'),physical_audit_specification=ref(asp));save();check(completed.returncode==0 and audit_result['complete_native_capped_primal_verified'],'original independent recoupled source/CN/root/moment/physical gates');check(report['native_evaluations']==report['operator_evaluations']==report['reference_RK45_integrations']==1 and report['AD_calls']==0,'one model/operator/independent audit only');report.update(status='measured',stage='complete',native_source_compensated_continuity_half_physically_verified=True,scope='V19viscosity-following source plus compensated continuity/probe7 at the exact176field input of the failed half-step. Original source/CN/root/moment/energy/background/tracer/global/pressure/local and global continuity/free-surface/work criteria all pass. No velocity,pressure,mean-volume,input or tolerance correction. All field differences from the frozen failed output are recorded. Original failed batch remains failed; no complete paired time,derivative,spatial,topology or adoption claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','stage','native_source_compensated_continuity_half_physically_verified','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
