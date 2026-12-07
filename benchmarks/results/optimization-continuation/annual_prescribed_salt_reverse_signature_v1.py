"""One/two-step native products for cooling-cap/prescribed-salt physics."""
import ast,copy,hashlib,json,os,time,traceback,zipfile
from pathlib import Path
from importlib import metadata
os.environ.update(JAX_PLATFORMS='cuda,cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION='0.45',XLA_FLAGS='--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1')
from benchmarks.ad_demos.baseline import configure
configure('gpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.research_ocean import ResearchOcean,CONTROL_NAMES
from benchmarks.ad_demos.matrix import CASES
from veros.checkpointing import CheckpointedIntegrator,BinomialSchedule
from veros.core.external.solvers.scipy_jax import JAXSciPySolver
from annual_ice_prescribed_salt_policy_v1 import install
B=Path(__file__).resolve().parent;R=B.parents[2];SP=B/'annual-prescribed-salt-reverse-signature-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'annual-prescribed-salt-reverse-signature-v1-gpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',ordinary_steps=0,timestep_JVP_products=0,checkpoint_sweeps=0,control_VJP_products=0,trace_calls=0,compile_calls=0,timing={},responses=[],reverse=[],snapshot_bytes=0)
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):assert ref(item['path'])==item;return Path(item['path'])
def save():
 report['seconds']=time.perf_counter()-START
 try:report['device_memory']=jax.devices('gpu')[0].memory_stats()
 except Exception:pass
 (OUT/'result.json').write_text(json.dumps(report,indent=2)+'\n')
def arrays(name,values):
 p=OUT/(name+'.npz');assert not p.exists()
 with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for key,value in values.items():
   with z.open(key+'.npy','w',force_zip64=True) as f:np.lib.format.write_array(f,np.asarray(value),allow_pickle=False)
 report['snapshot_bytes']+=p.stat().st_size;assert report['snapshot_bytes']<=S['budget']['maximum_snapshot_bytes'];return ref(p)
def payload(carry,floating=False):
 result={n:v for n,v in carry.variables.items() if not floating or np.issubdtype(v.dtype,np.floating)}
 for name,values in carry.diagnostics.items():result.update({'diagnostic_'+name+'_'+n:v for n,v in values.items() if not floating or np.issubdtype(v.dtype,np.floating)})
 if not floating:result.update(carry_failure_code=carry.failure_code,carry_failed_iteration=carry.failed_iteration)
 return result
def read(item):
 with np.load(checked(item),allow_pickle=False) as z:return {n:z[n] for n in z.files}
def compare(carry,item):
 a=read(item);b={n:np.asarray(v) for n,v in payload(carry).items()};assert a.keys()==b.keys() and all(np.array_equal(a[n],b[n]) for n in a),'all172native checkpoint replay'
report.update(producer=ref(__file__),specification=ref(SP));save()
try:
 versions={n:metadata.version(n) for n in ('jax','jaxlib','numpy','scipy')};report['runtime']=dict(versions=versions,device_kinds=[d.device_kind for d in jax.devices('gpu')],cpu_affinity=sorted(os.sched_getaffinity(0)))
 checked(S['policy']);proof=json.loads(checked(S['source_preflight']).read_text());assert proof['status']=='verified_frozen_source' and proof['joint_source_continuity_passes'];parent=json.loads(checked(S['annual_parent']).read_text())
 assert all(versions[n]==parent['provenance']['versions'][n] for n in versions),'same original numerical versions'
 for n,h in parent['provenance']['source_sha256'].items():
  if n.startswith('veros/') or n in ('benchmarks/ad_demos/research_ocean.py','benchmarks/ad_demos/responses.py'):assert ref(R/n)['sha256']==h,n
 report['policy']=install(OUT);assert report['policy']['helper']==S['policy'];config=dict(parent['config'],artifact_directory=str(OUT),spinup_steps=0);ocean=ResearchOcean(config,CASES['calibration_trajectory']);prepared=ocean.prepared
 with np.load(checked(S['incoming']),allow_pickle=False) as z:
  expected=set(payload(ocean.initial));assert set(z.files)==expected and len(expected)==172
  values={n:jnp.asarray(z[n].astype(np.float64) if z[n].dtype.kind=='f' else z[n]) for n in ocean.initial.variables.fields()};ocean.initial=prepared.replace_variables(ocean.initial,**values)
  diagnostics={}
  for name,template in ocean.initial.diagnostics.items():
   item=copy.copy(template)
   with item.unlock():item.update({n:jnp.asarray(z['diagnostic_'+name+'_'+n].astype(np.float64) if z['diagnostic_'+name+'_'+n].dtype.kind=='f' else z['diagnostic_'+name+'_'+n]) for n in item.fields()})
   diagnostics[name]=item
  ocean.initial=ocean.initial._replace(diagnostics=diagnostics,failure_code=jnp.asarray(z['carry_failure_code']),failed_iteration=jnp.asarray(z['carry_failed_iteration']))
  for n,v in payload(ocean.initial).items():assert np.array_equal(np.asarray(v),z[n].astype(np.float64) if z[n].dtype.kind=='f' else z[n]),n
 report['incoming_cast']=arrays('incoming-native-float64',payload(ocean.initial))
 state=prepared._make_state(ocean.initial.variables);solver=JAXSciPySolver(state);jax.block_until_ready(solver._coefficients);diags,offsets,mask,scale=solver._coefficients;actual=dict(offsets=np.asarray(offsets,dtype=np.int32),boundary_mask=np.asarray(mask),rhs_scale=np.asarray(scale),**{'diagonal_'+str(i):np.asarray(v) for i,v in enumerate(diags)})
 with np.load(checked(S['GPU_operator']),allow_pickle=False) as old:assert actual.keys()==set(old.files) and all(np.array_equal(v,old[n]) for n,v in actual.items()),'exactoriginal GPUA64operator'
 prepared._template._linear_solver=solver;ocean.sim.state._linear_solver=solver;report['operator']=arrays('exact-native-pressure-operator',actual)
 report['settings']=dict(ocean.sim.state.settings.items());report['config']=config;report['control_names']=[CONTROL_NAMES[i] for i in S['control_indices']];report['wind_pattern']=arrays('wind-pattern',dict(values=ocean.wind))
 def controlled(z):return ocean.controls(jnp.zeros(len(CONTROL_NAMES)).at[jnp.asarray(S['control_indices'])].set(z))
 point=jnp.zeros(3);start,parameters=controlled(point);report['baseline_initial']=arrays('controlled-baseline-initial',payload(start));parameter_base={n:np.asarray(v) for n,v in parameters.items()}
 for n,v in parameters.items():parameter_base[n]=np.asarray(v)
 report['baseline_parameters']=arrays('controlled-baseline-parameters',parameter_base)
 def response(z):
  carry,p=controlled(z);values=[]
  for _ in range(2):carry,_=prepared.step(carry,parameters=p);values.append(ocean.observe(carry))
  return jnp.stack(values)
 native=json.loads(checked(S['native_forward']).read_text());audit=json.loads(checked(S['forward_verification']).read_text());assert native['status']=='measured_forward' and audit['status']=='verified' and audit['all_derivative_groups_pass'] and audit['all_Taylor_checks_pass']
 for key in ('baseline_initial','baseline_parameters','operator'):
  actual=read(report[key]);old=read(native[key]);assert actual.keys()==old.keys() and all(np.array_equal(v,old[n]) for n,v in actual.items()),'exact saved '+key
 report['native_forward']=S['native_forward'];report['forward_verification']=S['forward_verification']
 def restore(item):
  a=read(item);carry=prepared.replace_variables(start,**{n:jnp.asarray(a[n]) for n in start.variables.fields()});diagnostics={}
  for name,template in carry.diagnostics.items():
   d=copy.copy(template)
   with d.unlock():d.update({n:jnp.asarray(a['diagnostic_'+name+'_'+n]) for n in d.fields()})
   diagnostics[name]=d
  carry=carry._replace(diagnostics=diagnostics,failure_code=jnp.asarray(a['carry_failure_code']),failed_iteration=jnp.asarray(a['carry_failed_iteration']));compare(carry,item);return carry
 c0=start;c1=restore(native['baseline_endpoints'][0]);c2=restore(native['baseline_endpoints'][1]);seed=read(native['products'])['seed'];driver=CheckpointedIntegrator(prepared,terminal_objective=lambda c:jnp.vdot(jnp.asarray(seed),ocean.observe(c)),reverse_compiler_options={'xla_backend_optimization_level':0})
 def signature(arguments):
  leaves,tree=jax.tree.flatten_with_path(arguments);rows=[]
  for path,value in leaves:
   aval=jax.core.get_aval(value);rows.append(dict(path=jax.tree_util.keystr(path),shape=list(aval.shape),dtype=str(aval.dtype),weak_type=aval.weak_type,sharding=str(getattr(value,'sharding',None))))
  return tree,rows
 def timed(name,fn):
  report['stage']=name;save();began=time.perf_counter();value=fn();report['timing'][name]=time.perf_counter()-began;report['trace_calls']+=1;save();return value
 terminal=timed('trace-terminal',lambda:jax.eval_shape(driver._terminal,c2,parameters))[1][0]
 out=timed('trace-reverse',lambda:jax.eval_shape(driver._reverse,c1,parameters,{},terminal));back=out[0]
 fshape=timed('trace-forward',lambda:jax.eval_shape(driver._forward,c0,parameters,{}))[0]
 # Sharding is reported separately because cotangents here are abstract shapes.
 args1=(c1,parameters,{},terminal);args0=(c0,parameters,{},back);t1,r1=signature(args1);t0,r0=signature(args0);report['reverse_tree_equal']=t1==t0
 def changes(a,b):return [dict(first=x,second=y) for x,y in zip(a,b,strict=True) if {k:v for k,v in x.items() if k!='sharding'}!={k:v for k,v in y.items() if k!='sharding'}]
 report['reverse_signature_differences']=changes(r1,r0);report['reverse_signatures']=[r1,r0]
 tf,rf=signature(fshape);ti,ri=signature(c0);report['forward_tree_equal']=tf==ti;report['forward_signature_differences']=changes(rf,ri)
 texts=[]
 for label,args in [('day1-input',args1),('initial-input',args0)]:
  lowered=timed('lower-'+label,lambda:driver._reverse.lower(*args));text=lowered.as_text(debug_info=False);path=OUT/(label+'.stablehlo.mlir');path.write_text(text);texts.append(text);report.setdefault('lowered',[]).append(dict(label=label,IR=ref(path),bytes=path.stat().st_size));assert sum(x['bytes'] for x in report['lowered'])<=S['budget']['maximum_IR_bytes'];save()
 report['lowered_IR_equal']=texts[0]==texts[1];report['single_signature']=report['reverse_tree_equal'] and not report['reverse_signature_differences'] and report['lowered_IR_equal'];report['environment']={k:os.environ.get(k) for k in ('XLA_FLAGS','JAX_LOG_COMPILES','XLA_PYTHON_CLIENT_MEM_FRACTION','JAX_COMPILATION_CACHE_DIR')};report.update(status='measured_signature',stage='complete',decision='No numerical model/AD product was executed. Matching signatures/IR excludes a changed input/cotangent graph as the cause for this pair; mismatch identifies the exact trace dependency. Compilation performance and two-step transpose remain unmeasured.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','single_signature','stage','seconds','error')}),flush=True)
if report['status']!='measured_signature':raise SystemExit(1)
