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
B=Path(__file__).resolve().parent;R=B.parents[2];SP=B/'annual-prescribed-salt-reverse-reuse-v3-specification.json';S=json.loads(SP.read_text());OUT=B/'annual-prescribed-salt-reverse-reuse-v3-gpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',ordinary_steps=0,timestep_JVP_products=0,checkpoint_sweeps=0,control_VJP_products=0,trace_calls=0,compile_calls=0,timing={},responses=[],reverse=[],snapshot_bytes=0)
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
   rows.append(dict(path=jax.tree_util.keystr(path),shape=list(value.shape),dtype=str(value.dtype),weak_type=getattr(value,'weak_type',False),sharding=str(getattr(value,'sharding',None))))
  return tree,rows
 def timed(name,fn):
  report['stage']=name;save();began=time.perf_counter();value=fn();report['timing'][name]=time.perf_counter()-began;report['trace_calls']+=1;save();return value
 proof=json.loads(checked(S['signature_proof']).read_text());assert proof['status']=='measured_signature' and proof['single_signature'];report['signature_proof']=S['signature_proof']
 terminal_shape=timed('trace-terminal',lambda:jax.eval_shape(driver._terminal,c2,parameters))[1][0]
 reverse_args=(c1,parameters,{},terminal_shape);lowered=timed('lower-reverse',lambda:driver._reverse.lower(*reverse_args));ir=lowered.as_text(debug_info=False);irpath=OUT/'reverse.stablehlo.mlir';irpath.write_text(ir);report['reverse_IR']=ref(irpath);report['IR_matches_signature_proof']=report['reverse_IR']['sha256']==proof['lowered'][0]['IR']['sha256'];assert report['IR_matches_signature_proof'],'identical tested reverse graph'
 report['compile_calls']=0;report['compiled_executables']={};report['execution_counts']=dict(forward=0,terminal=0,reverse=0);report['execution_seconds']=dict(forward=0.,terminal=0.,reverse=0.);report['memory_profile_reuses']=dict(forward=0,terminal=0,reverse=0)
 def compile_once(name,lowering):
  report['stage']='compile-'+name;save();began=time.perf_counter();executable=lowering.compile();report['timing']['compile-'+name]=time.perf_counter()-began;report['compile_calls']+=1;report['compiled_executables'][name]=dict(fingerprint=str(executable.runtime_executable().fingerprint),compiler_options=driver.reverse_compiler_options if name=='reverse' else None);save();return executable
 # Keep the original lowering object so memory profiling uses this executable.
 class ReusedLowering:
  def __init__(self,name,executable):self.name,self.executable=name,executable
  def compile(self):report['memory_profile_reuses'][self.name]+=1;return self.executable
 class ReusedFunction:
  def __init__(self,name,arguments,executable,original):self.name,self.executable,self.original=name,executable,original;self.tree,self.rows=signature(arguments);self.shape=[{k:v for k,v in r.items() if k!='sharding'} for r in self.rows]
  def validate(self,arguments):
   tree,rows=signature(arguments);assert tree==self.tree and [{k:v for k,v in r.items() if k!='sharding'} for r in rows]==self.shape,'single executable signature '+self.name
  def __call__(self,*arguments):
   if any(isinstance(v,jax.core.Tracer) for v in jax.tree.leaves(arguments)):
    report.setdefault('abstract_wrapper_calls',{}).setdefault(self.name,0);report['abstract_wrapper_calls'][self.name]+=1;return self.original.__wrapped__(*arguments)
   self.validate(arguments);report['stage']='execute-'+self.name;save();began=time.perf_counter();value=self.executable(*arguments);jax.block_until_ready(value);report['execution_counts'][self.name]+=1;report['execution_seconds'][self.name]+=time.perf_counter()-began;assert report['execution_counts'][self.name]<={'forward':4,'reverse':2,'terminal':1}[self.name];save();return value
  def lower(self,*arguments):self.validate(arguments);return ReusedLowering(self.name,self.executable)
  def _cache_size(self):return 1
 # Exercise the host driver's tracing route before any expensive compilation.
 prototype=ReusedFunction('reverse',reverse_args,None,driver._reverse);abstract_reverse=timed('validate-wrapper-reverse',lambda:jax.eval_shape(prototype,*reverse_args));expected_reverse=timed('validate-original-reverse',lambda:jax.eval_shape(driver._reverse,*reverse_args));check_tree_a,check_rows_a=signature(abstract_reverse);check_tree_b,check_rows_b=signature(expected_reverse);assert check_tree_a==check_tree_b and check_rows_a==check_rows_b,'unchanged abstract reverse contract'
 prototype=ReusedFunction('terminal',(c2,parameters),None,driver._terminal);abstract_terminal=timed('validate-wrapper-terminal',lambda:jax.eval_shape(prototype,c2,parameters));expected_terminal=timed('validate-original-terminal',lambda:jax.eval_shape(driver._terminal,c2,parameters));check_tree_a,check_rows_a=signature(abstract_terminal);check_tree_b,check_rows_b=signature(expected_terminal);assert check_tree_a==check_tree_b and check_rows_a==check_rows_b,'unchanged abstract terminal contract';report['abstract_wrapper_validated_before_compilation']=True;save()
 reverse_executable=compile_once('reverse',lowered);driver._reverse=ReusedFunction('reverse',reverse_args,reverse_executable,driver._reverse)
 forward_args=(c0,parameters,{});forward_lowered=timed('lower-forward',lambda:driver._forward.lower(*forward_args));driver._forward=ReusedFunction('forward',forward_args,compile_once('forward',forward_lowered),driver._forward)
 terminal_args=(c2,parameters);terminal_lowered=timed('lower-terminal',lambda:driver._terminal.lower(*terminal_args));driver._terminal=ReusedFunction('terminal',terminal_args,compile_once('terminal',terminal_lowered),driver._terminal)
 report['stage']='checkpoint-replay';save();began=time.perf_counter();value=driver.value_and_grad(c0,n_steps=2,parameters=parameters,schedule=BinomialSchedule(2,ram_checkpoints=2),checkpoint_device=jax.devices('gpu')[0]);report['timing']['checkpoint_replay']=time.perf_counter()-began;report['checkpoint_sweeps']=1;compare(value.final,native['baseline_endpoints'][1]);report['statistics']=value.statistics
 _,pullback=jax.vjp(controlled,point);gradient=np.asarray(pullback((value.gradient,value.parameter_gradient))[0]);report['control_VJP_products']=1;expected=seed@read(native['products'])['jacobian'][1];assert np.isfinite(gradient).all() and np.allclose(gradient,expected,rtol=1e-5,atol=1e-9),'two-step control transpose';assert np.isclose(float(value.value),seed@read(native['products'])['baseline'][1],rtol=1e-10,atol=1e-9),'terminal objective'
 floating=payload(value.gradient,True);assert all(np.isfinite(np.asarray(v)).all() for v in floating.values());report['result']=dict(steps=2,value=float(value.value),gradient=gradient.tolist(),expected_gradient=expected.tolist(),carry_gradient=arrays('carry-gradient-2',floating),parameter_gradient=arrays('parameter-gradient-2',value.parameter_gradient),endpoint=arrays('checkpoint-end-2',payload(value.final)))
 assert report['execution_counts']==dict(forward=2,terminal=1,reverse=2) and report['compile_calls']==3;report.update(status='measured_reverse',stage='complete',decision='Two-step checkpoint response uses exactly one precompiled executable per existing forward/reverse/terminal graph. All172fields replay bitwise, complete initial floatingcotangent finite, scalarcontroltranspose matches existingJVP. Independent savedcheck required. No corechange, originalannual clearance or generalperformance adoption.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
finally:save()
print(json.dumps({k:report.get(k) for k in ('status','stage','seconds','compile_calls','execution_counts','error')}),flush=True)
if report['status']!='measured_reverse':raise SystemExit(1)
