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
B=Path(__file__).resolve().parent;R=B.parents[2];SP=B/'annual-ice-prescribed-salt-products-v4-specification.json';S=json.loads(SP.read_text());OUT=B/'annual-ice-prescribed-salt-products-v4-gpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',ordinary_steps=0,timestep_JVP_products=0,checkpoint_sweeps=0,control_VJP_products=0,responses=[],reverse=[],snapshot_bytes=0)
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
 reused=json.loads(checked(S['reused_forward']).read_text());oldguard=json.loads(checked(S['reused_guard']).read_text());assert oldguard['status']=='resource_stop' and oldguard['stop_reason']=='process_memory_limit';assert reused['stage']=='checkpoint-1' and reused['ordinary_steps']==2 and reused['timestep_JVP_products']==6 and reused['checkpoint_sweeps']==0
 assert report['runtime']==reused['runtime'] and report['policy']['helper']==reused['policy']['helper']
 for key in ('baseline_initial','baseline_parameters','operator'):
  actual=read(report[key]);old=read(reused[key]);assert actual.keys()==old.keys() and all(np.array_equal(v,old[n]) for n,v in actual.items()),'same reused '+key
 baseline_end=reused['baseline_endpoints'];products=read(reused['products']);baseline=products['baseline'];jacobian=products['jacobian'];seed=products['seed'];assert baseline.shape==(2,64) and jacobian.shape==(2,64,3)
 report.update(baseline_endpoints=baseline_end,products=reused['products'],reused_forward=S['reused_forward'],reused_forward_counts=dict(ordinary_steps=2,timestep_JVP_products=6),JVP_primal_maximum_differences=reused['JVP_primal_maximum_differences']);save()
 prior=json.loads(checked(S['reused_reverse']).read_text());rguard=json.loads(checked(S['reused_reverse_guard']).read_text());assert rguard['status']=='resource_stop' and rguard['stop_reason']=='process_memory_limit';assert prior['stage']=='checkpoint-2' and prior['checkpoint_sweeps']==1 and len(prior['reverse'])==1 and prior['reverse'][0]['steps']==1
 for key in ('baseline_initial','baseline_parameters','operator'):
  old=read(prior[key]);actual=read(report[key]);assert old.keys()==actual.keys() and all(np.array_equal(v,old[n]) for n,v in actual.items())
 report['reverse']=prior['reverse'].copy();report['reused_reverse']=S['reused_reverse'];report['reused_reverse_counts']=dict(checkpoint_sweeps=1,control_VJP_products=1,timestep_or_product_evaluations=3);save()
 for control in range(3):
  for epsilon in S['FD_scales']:
   for sign in (1,-1):
    report['stage']=f'ordinary-{control}-{epsilon}-{sign}';save();z=np.eye(3)[control]*epsilon*sign;carry,p=controlled(jnp.asarray(z));initial=arrays(f'initial-{control}-{epsilon}-{sign}',payload(carry));par={n:np.asarray(v) for n,v in p.items()};par.update({n:np.asarray(v) for n,v in p.items()});pref=arrays(f'parameters-{control}-{epsilon}-{sign}',par);endpoints=[];values=[]
    for clock in range(2):
     carry,_=prepared.step(carry,parameters=p);jax.block_until_ready(carry);prepared.check_status(carry);report['ordinary_steps']+=1;endpoints.append(arrays(f'end-{control}-{epsilon}-{sign}-{clock+1}',payload(carry)));values.append(np.asarray(ocean.observe(carry)).tolist())
    report['responses'].append(dict(control=control,epsilon=epsilon,sign=sign,controls=z.tolist(),initial=initial,parameters=pref,endpoints=endpoints,values=values));save()
 terminal=lambda c:jnp.vdot(jnp.asarray(seed),ocean.observe(c));driver=CheckpointedIntegrator(prepared,terminal_objective=terminal,reverse_compiler_options={'xla_backend_optimization_level':0})
 for count in (2,):
  report['stage']='checkpoint-'+str(count);save();result=driver.value_and_grad(start,n_steps=count,parameters=parameters,schedule=BinomialSchedule(count,ram_checkpoints=2),checkpoint_device=jax.devices('gpu')[0]);report['checkpoint_sweeps']+=1;compare(result.final,baseline_end[count-1])
  _,pullback=jax.vjp(controlled,point);gradient=np.asarray(pullback((result.gradient,result.parameter_gradient))[0]);report['control_VJP_products']+=1;assert np.isfinite(gradient).all();floating=payload(result.gradient,True);assert all(np.isfinite(np.asarray(v)).all() for v in floating.values());assert np.allclose(gradient,seed@jacobian[count-1],rtol=1e-5,atol=1e-9),'nativecontrol transpose'
  report['reverse'].append(dict(steps=count,value=float(result.value),gradient=gradient.tolist(),statistics=result.statistics,carry_gradient=arrays('carry-gradient-'+str(count),floating),parameter_gradient=arrays('parameter-gradient-'+str(count),result.parameter_gradient),endpoint=arrays('checkpoint-end-'+str(count),payload(result.final))));save()
 assert report['ordinary_steps']==24 and report['timestep_JVP_products']==0 and report['checkpoint_sweeps']==1 and report['control_VJP_products']==1 and len(report['reverse'])==2
 reverse_steps=sum(sum(r['statistics'][k] for k in ('forward_steps','recomputed_steps','reverse_steps')) for r in report['reverse'] if r['steps']==2);report['total_timestep_or_product_evaluations']=24+reverse_steps;assert report['total_timestep_or_product_evaluations']<=S['budget']['maximum_timestep_or_product_evaluations']
 report['including_reused_timestep_or_product_evaluations']=report['total_timestep_or_product_evaluations']+11;report.update(status='measured',stage='native_products_complete',decision='One/two-step native threecontrol JVP and checkpoint VJP measured with all172replays. Independently computed extended ordinaryreference and physical/numerical decisions required. Newsourcepolicy only; no originalannual gate clearance.')
except Exception as e:report.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
finally:
 jax.effects_barrier();save()
print(json.dumps({k:report.get(k) for k in ('status','stage','seconds','ordinary_steps','error')}),flush=True)
if report['status']!='measured':raise SystemExit(1)
