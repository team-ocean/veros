"""Complete native64x2 capped primal interval with full diagnostic capture."""
import os
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);os.environ['JAX_PLATFORMS']='cpu'
from pathlib import Path
import ast,hashlib,json,time,traceback,zipfile
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from native_midpoint_background_contribution_probe_v3 import install
from native_capped_full_simulation_v4 import simulation
B=Path(__file__).resolve().parent;SP=B/'native-symmetric-full-primal-v1-specification.json';SPEC=json.loads(SP.read_text());OUT=B/'native-symmetric-full-primal-v1-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',checks=[],native_evaluations=0,operator_evaluations=0,AD_calls=0,snapshot_bytes=0,timing=dict(snapshot_seconds=0.))
def ref(p):p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(v):assert ref(v['path'])==v;return Path(v['path'])
def read(v):
 with np.load(checked(v),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def check(v,name):report['checks'].append(dict(name=name,passed=bool(v)));save();assert bool(v),name

report.update(producer=ref(__file__),specification=ref(SP));save()
try:
 checked(SPEC['producer']);checked(SPEC['policy']);checked(SPEC['primitive']);checked(SPEC['simulation']);checked(SPEC['conditional_primitive']);parent=json.loads(checked(SPEC['coupled_primal']).read_text());check(parent['native_coupled_primals_verified'],'five reference-compatible native coupled roots');s=parent['settings'];source=json.loads(checked(SPEC['source_specification']).read_text());native=json.loads(checked(source['native_configuration']).read_text());a=read(native['cases'][0]['initial']);base=read(source['unperturbed_initial'])
 for p,names in [(checked(source['fixture_helper']),{'fixture','stratification'}),(checked(SPEC['carry_helper']),{'snapshot'})]:
  nodes=[n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(nodes)==len(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),globals())
 transform=json.loads(checked(SPEC['source_change']).read_text());text=checked(transform['variant']).read_text()
 for edit in reversed(transform['changes']):check(text.count(edit['variant'])==1,'reversible full-state policy change');text=text.replace(edit['variant'],edit['original'])
 check(text==checked(transform['original']).read_text(),'all other original native caller equations retained')
 for item in SPEC['native_sources']:checked(item)
 data=fixture(a,base,64,1.,s);initial=dict(temp=data['temp'],salt=data['salt'],u=data['u'],w=data['w'],tke=data['energy'],bank=data['bank'],forcing=data['forcing']);policy=install();model=simulation(initial=initial,dt_seconds=s['dt_mom']);
 with model.state.settings.unlock():model.state.settings.AB_eps=-.5
 prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);carry=prepared.pack(model.state);report['settings']=dict(model.state.settings.items());report['policy']={n:v for n,v in policy.items() if not callable(v)};report['provenance']=collect(dict(setup='native_capped_full_primal_v1',device='cpu'),source_directory=OUT/'sources');report['initial'],report['carry_schema']=snapshot(OUT/'initial.npz',carry);full=read(report['initial']);r=(slice(2,-2),slice(2,-2));t0=int(full['tau'])
 for name,value in [('temp',data['temp']),('salt',data['salt']),('u',data['u']),('w',data['w']),('tke',data['energy'])]:
  actual=full[name][r];expected=np.broadcast_to(value[:,None,:,None],actual.shape);check(np.array_equal(actual,expected),'exact smooth incoming histories '+name)
 check(np.array_equal(full['research_background_energy'][r],np.broadcast_to(data['bank'][:,None,:],(64,2,4))),'exact finite background histories');check(np.array_equal(full['dzt'],a['dzt']) and np.array_equal(full['dzw'],a['dzw']) and np.all(full['dxt']==data['dx']) and np.all(full['dyt']==1e5),'fixed domain and vertical geometry');check(all(np.all(full[name]==0) for name in ('v','dtemp','dsalt','du','dv','dtke','psi','ssh')),'unchanged zero meridional velocity/tendencies/free-surface histories')
 for name,value in s.items():
  if name not in ('nx','identifier','AB_eps'):check(report['settings'][name]==value,'unchanged physical setting '+name)
 retained_initial=json.loads(checked(SPEC['exact_initial_parent']).read_text());old_initial=read(retained_initial['initial']);check(len(old_initial)==173 and all(np.array_equal(full[n],old_initial[n]) for n in old_initial),'all173 original input fields bitwise unchanged');check(report['settings']['AB_eps']==-.5,'declared Euler momentum startup');check(json.loads(checked(SPEC['oracle_calibration']).read_text())['status']=='verified','changed independent oracle calibrated before model call')
 check(all(np.array_equal(full[name][2:-2,2],full[name][2:-2,3]) for name in ('temp','salt','u','w','tke','Nsqr','research_background_energy')),'both complete physical rows symmetric before reduction')
 report['stage']='native-operator';report['operator_evaluations']=1;save();op=np.asarray(policy['transport_generator'](model.state));p=OUT/'incoming-generator.npz';np.savez_compressed(p,generator=op);report['transport_generator']=ref(p);indices=(np.arange(64)[:,None]*8+np.arange(4)[None,:]).ravel();jndices=indices+4;check(op.shape==(512,512) and np.isfinite(op).all(),'finite full512node native upwind operator');check(np.allclose(op[np.ix_(indices,indices)],data['up'],rtol=1e-12,atol=1e-18) and np.allclose(op[np.ix_(jndices,jndices)],data['up'],rtol=1e-12,atol=1e-18) and np.all(op[np.ix_(indices,jndices)]==0) and np.all(op[np.ix_(jndices,indices)]==0),'independent row operators match full native geometry without cross-row transport')
 report['stage']='complete-native-interval';report['native_evaluations']=1;save();final,_=prepared.step(carry);jax.block_until_ready(final);report['endpoint'],schema=snapshot(OUT/'endpoint.npz',final);check(schema==report['carry_schema'],'complete checkpoint schema retained');prepared.check_status(final);end=read(report['endpoint']);t1=int(end['tau']);check(full.keys()==end.keys() and all(full[n].shape==end[n].shape and full[n].dtype==end[n].dtype and np.isfinite(end[n]).all() for n in full),'complete finite full-state checkpoint');check(float(end['time']-full['time'])==s['dt_mom'] and int(end['itt'])==int(full['itt'])+1,'one complete native interval')
 retained=json.loads(checked(SPEC['retained_native']).read_text());previous=read(retained['endpoint']);report['original_field_bitwise_parity']={n:bool(np.array_equal(end[n],previous[n])) for n in previous};save()
 report['component_statistics']={n:float(end['research_capped_'+n]) for n in ('root_residual','RK_status','RK_accepted','RK_rejected','minimum_stage_energy')};save();check(report['component_statistics']['RK_status']==0 and report['component_statistics']['minimum_stage_energy']>=0,'native capped adaptive integration completed nonnegative');check(report['component_statistics']['root_residual']<=SPEC['iteration_relative_tolerance'],'device-resident native mean-root converged at original tolerance');check(np.all(end['tke'][r][:,:,:,t1]>=0) and np.all(end['research_background_energy']>=0),'strict physical and periodic-background nonnegativity');check(report['native_evaluations']<=1 and report['AD_calls']==0,'frozen native request budget');report.update(status='measured',stage='complete',decision='One complete native64x2x4 capped interval captured. Independent full-state equations,energy and free-surface audit required before derivative or longer-window work.',scope='Separate symmetric RK2 tracer transport/CN research map with actual pre/post-mixing captures. All512energy nodes and original173input fields retained plus3new stage observers. Euler momentum startup. Original sources, background/pressure/geometry and scientific criteria unchanged; native physical audit remains required. No derivative/time/adoption claim.')
except Exception:report.update(status='failed',error=traceback.format_exc())
finally:save()
print(json.dumps({n:report.get(n) for n in ('status','stage','native_evaluations','operator_evaluations','component_statistics','seconds','error')}))
if report['status']!='measured':raise SystemExit(1)
