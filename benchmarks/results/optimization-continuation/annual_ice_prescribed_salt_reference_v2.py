"""Independent extended ordinary trajectories for the prescribed salt pilot."""
import ast,copy,hashlib,json,os,time,traceback,zipfile
from pathlib import Path
from types import SimpleNamespace
try:
 import mpi4py
except ImportError:pass
else:mpi4py.rc.initialize=False
os.environ.update(VEROS_BACKEND='numpy',VEROS_DEVICE='cpu',VEROS_FLOAT_TYPE='float64')
import numpy as np
from annual_extended_native_reference_v2 import ReferenceSolvers,restore_model,install_extended_solvers,LD
B=Path(__file__).resolve().parent;R=B.parents[2];SP=B/'annual-ice-prescribed-salt-reference-v2-specification.json';S=json.loads(SP.read_text());OUT=B/'annual-ice-prescribed-salt-reference-v2-cpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',native_calls_requested=0,native_calls_completed=0,AD_calls=0,GPU_calls=0,cases=[],saved_bytes=0,checks=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item;return Path(item['path'])
def check(c,n):report['checks']+=1;assert bool(c),n
def scalar(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,(np.floating,np.integer)):return float(v)
 if isinstance(v,np.bool_):return bool(v)
 raise TypeError(type(v).__name__)
def save():report['seconds']=time.perf_counter()-START;(OUT/'result.json').write_text(json.dumps(report,indent=2,default=scalar)+'\n')
def arrays(name,values):
 p=OUT/(name+'.npz');assert not p.exists()
 with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for k,v in values.items():
   with z.open(k+'.npy','w',force_zip64=True) as f:np.lib.format.write_array(f,np.asarray(v),allow_pickle=False)
 report['saved_bytes']+=p.stat().st_size;check(report['saved_bytes']<=S['budget']['maximum_saved_bytes'],'snapshot cap');return ref(p)
def load(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def functions(path,names):
 nodes=[copy.deepcopy(n) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names];check(len(nodes)==len(names),'frozen helper functions');exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),globals())
def payload(state):
 out=dict(state.variables.items())
 for name,d in state.diagnostics.items():
  if name!='snapshot' and getattr(d,'variables',None) is not None:out.update({'diagnostic_'+name+'_'+n:v for n,v in d.variables.items()})
 out.update(carry_failure_code=state._reference_failure_code,carry_failed_iteration=state._reference_failed_iteration);return out
model=None
report.update(producer=ref(__file__),specification=ref(SP));save()
try:
 checked(S['helper']);native=json.loads(checked(S['native']).read_text());check(native['status']=='measured_forward','terminal native products');original=json.loads(checked(S['annual_parent']).read_text());template=json.loads(checked(S['template']).read_text());settings=native['settings'];config=original['config'];frame=template['original_day_one_frame'];check(settings==original['settings'],'unchanged baseline settings')
 from importlib import metadata
 versions={n:metadata.version(n) for n in ('jax','jaxlib','numpy','scipy')};check(versions==native['runtime']['versions'],'same numerical versions')
 for n,h in original['provenance']['source_sha256'].items():
  if n.startswith('veros/'):check(ref(R/n)['sha256']==h,n)
 from veros import runtime_settings
 runtime_settings.update(backend='numpy',device='cpu',float_type='float64',linear_solver='scipy',diskless_mode=True,mpi_comm=None)
 from annual_ice_prescribed_salt_policy_v1 import install
 report['policy']=install(OUT);check(report['policy']['helper']==S['policy'],'same source policy');functions(checked(S['inventory_helper']),{'inventory','projection','norm'});report['runtime']=dict(versions=versions,mantissa_bits=np.finfo(LD).nmant,itemsize=np.dtype(LD).itemsize,CPU_affinity=sorted(os.sched_getaffinity(0)));check(np.finfo(LD).nmant==63,'extended precision');
 cases=[dict(label='baseline',initial=native['baseline_initial'],parameters=native['baseline_parameters'],native_endpoints=native['baseline_endpoints'])]+[dict(label='control-'+str(i),initial=c['initial'],parameters=c['parameters'],native_endpoints=c['endpoints'],control=c['control'],epsilon=c['epsilon'],sign=c['sign']) for i,c in enumerate(native['responses'])]
 for case in cases:
  report['stage']=case['label'];save();solvers=ReferenceSolvers(checked(S['GPU_operator']));island=install_extended_solvers(solvers);model,observer,callback=restore_model(checked(frame['arrays']),'baseline',frame,settings,config,solvers,LD);state=model.state;a=load(case['initial']);check(set(a)==set(payload(state)) and len(a)==172,'full 172 incoming carry')
  with state.variables.unlock():state.variables.update({n:a[n].astype(LD) if a[n].dtype.kind=='f' else a[n].copy() for n in state.variables.fields()})
  for name,d in state.diagnostics.items():
   if name!='snapshot' and getattr(d,'variables',None) is not None:
    with d.variables.unlock():d.variables.update({n:a['diagnostic_'+name+'_'+n].astype(LD) if a['diagnostic_'+name+'_'+n].dtype.kind=='f' else a['diagnostic_'+name+'_'+n].copy() for n in d.variables.fields()})
  for n in ('failure_code','failed_iteration'):setattr(state,'_reference_'+n,a['carry_'+n].copy())
  check(all(np.array_equal(np.asarray(v).astype(a[n].dtype),a[n]) for n,v in payload(state).items()),'lossless actual GPU input promotion')
  p=load(case['parameters']);check(set(p)=={'K_iso_0','kappaH_0'},'two explicit physical parameters');state._settings=state.settings._with_parameters({n:v.astype(LD) for n,v in p.items()})
  for n in ('research_heat_mean','research_heat_seasonal','research_salt_mean','research_salt_seasonal'):check(np.all(getattr(state.variables,n)==0),'zero extra heat/salt')
  row=dict(**case,steps=[],island_sha256=hashlib.sha256(island.encode()).hexdigest(),callback_sha256=hashlib.sha256(callback.encode()).hexdigest());report['cases'].append(row)
  for k in range(2):
   before={n:np.asarray(v).copy() for n,v in payload(state).items()};report['native_calls_requested']+=1;check(report['native_calls_requested']<=26,'ordinary call cap');model.step(state);report['native_calls_completed']+=1;after=payload(state)
   check(after.keys()==before.keys() and len(after)==172,'full output schema')
   for n,v in after.items():
    v=np.asarray(v);check(v.shape==before[n].shape and v.dtype==before[n].dtype and np.isfinite(v).all(),'finite shape dtype '+n)
    if v.dtype.kind=='f':check(v.dtype==np.dtype(LD),'no downcast '+n)
   check(state._solver_residual_ok and int(state._reference_failure_code)==0 and int(state._reference_failed_iteration)==-1,'solver/status');check(after['time']-before['time']==settings['dt_tracer'] and after['itt']==before['itt']+1,'clock');check((int(after['taum1']),int(after['tau']),int(after['taup1']))==(int(before['tau']),int(before['taup1']),int(before['taum1'])),'history rotation');budget=inventory(before,after,settings)
   for r in solvers.records:
    if r['kind']=='TDMA':check(r['minimum_pivot']>0 and r['componentwise_backward_error']<=128*np.finfo(LD).eps,'runtime TDMA bounds')
   ep=arrays(case['label']+'-end-'+str(k+1),after);obs=np.asarray(observer.observe(SimpleNamespace(variables=state.variables)));check(np.allclose(obs,projection(after,settings),rtol=1e-12,atol=1e-12),'independent physical observer');oref=arrays(case['label']+'-obs-'+str(k+1),dict(values=obs));native_ep=load(case['native_endpoints'][k]);obs_native=projection(native_ep,settings);check(np.allclose(obs,obs_native,rtol=1e-10,atol=1e-9),'original native/reference primal tolerance')
   samples=[dict(kind=s['kind'],arrays=arrays(case['label']+'-linear-'+str(k+1)+'-'+str(j),{n:v for n,v in s.items() if n!='kind'})) for j,s in enumerate(solvers.samples)]
   row['steps'].append(dict(endpoint=ep,observation=oref,inventory=budget,solver_monitors=copy.deepcopy(solvers.records),selected_linear_samples=samples,primal_maximum_difference=float(np.max(abs(obs-obs_native)))));save();solvers.records.clear();solvers.samples.clear()
 check(report['native_calls_completed']==26,'26 completed ordinary steps');report.update(status='measured',stage='reference_complete',scope='Separate research source only. All three controls, both signs and original scales, one/two steps. Extended ordinary reference starts from actual GPU inputs; final saved audit required. No annual adoption or original gate clearance.')
except Exception as e:
 report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
 if model is not None:
  try:report['failed_carry']=arrays('failed-carry',payload(model.state))
  except Exception as problem:report['failed_archive_error']=str(problem)
finally:save()
print(json.dumps({n:report.get(n) for n in ('status','stage','seconds','native_calls_completed','error')}),flush=True)
if report['status']!='measured':raise SystemExit(1)
