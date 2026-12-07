"""Complete native64x2 capped primal interval with full diagnostic capture."""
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
from native_midpoint_background_contribution_probe_v5 import install
from native_capped_full_simulation_v4 import simulation
B=Path(__file__).resolve().parent;SP=B/'native-active-background-repair-primal-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-active-background-repair-primal-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',checks=[],native_evaluations=0,operator_evaluations=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.))
def ref(p):p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name

report.update(producer=ref(__file__),specification=ref(SP));save()
try:
 checked(SPEC['producer']);change=json.loads(checked(SPEC['source_change']).read_text());text=checked(change['variant']).read_text()
 for edit in reversed(change['changes']):check(text.count(edit['variant'])==1,'one reversible active fraction guard change');text=text.replace(edit['variant'],edit['original'])
 check(text==checked(change['original']).read_text(),'all other native policy statements unchanged')
 failed=json.loads(checked(SPEC['failing_native']).read_text());baseline=json.loads(checked(SPEC['native_baseline']).read_text());primary=json.loads(checked(baseline['specification']).read_text());source=json.loads(checked(primary['source_specification']).read_text());origin=json.loads(checked(source['native_configuration']).read_text());a=read(origin['cases'][0]['initial']);base=read(source['unperturbed_initial']);s=failed['settings']
 for item in SPEC['sources']:checked(item)
 for item,names in [(source['fixture_helper'],{'fixture','stratification'}),(primary['carry_helper'],{'snapshot','restore'})]:
  p=checked(item);nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 data=fixture(a,base,64,1.,s);initial=dict(temp=data['temp'],salt=data['salt'],u=data['u'],w=data['w'],tke=data['energy'],bank=data['bank'],forcing=data['forcing']);policy=install();model=simulation(initial=initial,dt_seconds=s['dt_mom']);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);report.update(settings=dict(model.state.settings.items()),carry_schema=failed['carry_schema'],control=failed['control'],epsilon=failed['epsilon'],sign=failed['sign'],interval=failed['interval'],policy={n:v for n,v in policy.items() if not callable(v)},provenance=collect(dict(setup='native_active_background_repair_primal_v1',device='cpu'),source_directory=OUT/'sources'));check(report['settings']==s,'identical failing physical settings')
 for name in ('runtime','versions','native_extensions','cpu_affinity'):check(report['provenance'][name]==baseline['provenance'][name],'same runtime '+name)
 current=restore(failed['initial'],prepared.pack(model.state),report['carry_schema']);report['initial'],schema=snapshot(OUT/'initial.npz',current);incoming=read(report['initial']);old=read(failed['initial']);check(schema==report['carry_schema'] and incoming.keys()==old.keys() and all(np.array_equal(incoming[n],old[n]) for n in old),'exact176-field failing input preserved');prepared.install(current,model.state);report.update(stage='incoming-operator',operator_evaluations=1);save();q=np.asarray(policy['transport_generator'](model.state));p=OUT/'incoming-generator.npz';np.savez_compressed(p,generator=q);report['transport_generator']=ref(p);original_q=read(failed['transport_generator'])['generator'];check(np.allclose(q,original_q,rtol=1e-12,atol=1e-18),'unchanged native input transport operator');report.update(stage='changed-active-guard-native-step',native_evaluations=1);save();final,_=prepared.step(current);jax.block_until_ready(final);report['endpoint'],schema=snapshot(OUT/'endpoint.npz',final);prepared.check_status(final);value=read(report['endpoint']);original=read(failed['endpoint']);report['endpoint_bitwise_parity']={n:bool(np.array_equal(value[n],original[n])) for n in value};report['changed_fields']={n:float(np.max(abs(value[n]-original[n]))) for n in value if not np.array_equal(value[n],original[n])};save();check(schema==report['carry_schema'] and len(value)==176 and all(np.isfinite(v).all() for v in value.values()),'complete finite repaired endpoint');check(np.all(value['research_background_energy']>=0) and np.all(value['tke'][2:-2,2:-2,:,int(value['tau'])]>=0),'original strict nonnegative stored energies')
 for name,actual in value.items():
  if name=='research_capped_trace':continue
  moment=name in ('tke','tke_diss','research_capped_mean_energy','research_capped_mean_kappa','research_capped_mean_heat');rtol,atol=(1e-11,1e-16) if moment else (1e-12,1e-11);check(np.allclose(actual,original[name],rtol=rtol,atol=atol),'original non-roundoff physical value parity '+name)
 report['component_statistics']={n:float(value['research_capped_'+n]) for n in ('root_residual','RK_status','RK_accepted','RK_rejected','minimum_stage_energy')};check(value['research_capped_root_residual']<=1e-13 and value['research_capped_RK_status']==0 and value['research_capped_minimum_stage_energy']>=0,'original repaired native root/RK criteria');r=(slice(2,-2),slice(2,-2));report['minimum_background']=float(value['research_background_energy'][r][...,:3].min());report['original_minimum_background']=float(original['research_background_energy'][r][...,:3].min());check(report['native_evaluations']==1 and report['AD_calls']==0,'one changed-source primal only');report.update(status='measured',stage='complete',scope='Exact existing negative.0003control third-interval input, one existing8epsilonactive-roundoff guard extension. No clipping/recharge,threshold or input changes. Complete176fields preserved/captured and original physical parity checked; independent physical audit required before finite-response or derivative reuse.');save()
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','native_evaluations','minimum_background','original_minimum_background','changed_fields','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
