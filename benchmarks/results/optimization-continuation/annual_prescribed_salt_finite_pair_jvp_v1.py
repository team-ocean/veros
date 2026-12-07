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
B=Path(__file__).resolve().parent;R=B.parents[2];SP=B/'annual-prescribed-salt-finite-pair-jvp-v1-specification.json';S=json.loads(SP.read_text());OUT=B/'annual-prescribed-salt-finite-pair-jvp-v1-gpu';OUT.mkdir(exist_ok=False);START=time.perf_counter();report=dict(status='running',stage='admission',ordinary_steps=0,timestep_JVP_products=0,checkpoint_sweeps=0,control_VJP_products=0,timestep_JVP_requested=0,timestep_JVP_completed=0,timing={},responses=[],reverse=[],snapshot_bytes=0)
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
 pair=json.loads(checked(S['pair_report']).read_text());proof=json.loads(checked(S['pair_verification']).read_text());decision=json.loads(checked(S['pair_decision']).read_text());assert pair['status']=='measured' and proof['status']=='verified' and proof['coupled_pair_passes'] and decision['local_forward_reverse_gate_passes'];report['pair_report']=S['pair_report'];report['pair_verification']=S['pair_verification']
 a0=read(pair['cases'][0]['initial']);a1=read(pair['cases'][1]['initial']);assert len(a0)==172 and a0.keys()==a1.keys();start=ocean.initial;assert set(payload(start))==set(a0)
 for n,v in payload(start).items():assert np.array_equal(np.asarray(v),a0[n].astype(np.float64) if a0[n].dtype.kind=='f' else a0[n]),'unaltered rounded actual baseline '+n
 e=np.longdouble(str(S['coordinate']));direction={};rounding={}
 for n in a0:
  assert a0[n].dtype==a1[n].dtype and a0[n].shape==a1[n].shape
  if a0[n].dtype.kind=='f':
   assert a0[n].dtype==np.dtype(np.longdouble);wide=(a1[n]-a0[n])/e;direction[n]=wide.astype(np.float64);rounding[n]=dict(baseline_maximum_absolute=float(np.max(abs(a0[n].astype(np.float64).astype(np.longdouble)-a0[n]))),direction_maximum_absolute=float(np.max(abs(direction[n].astype(np.longdouble)-wide))))
  else:assert np.array_equal(a0[n],a1[n]),'fixed integer/boolean fields '+n
 p0=read(pair['cases'][0]['parameters']);p1=read(pair['cases'][1]['parameters']);assert p0.keys()==p1.keys()=={'K_iso_0','kappaH_0'};parameters={n:jnp.asarray(p0[n].astype(np.float64)) for n in p0};pdirection={n:((p1[n]-p0[n])/e).astype(np.float64) for n in p0}
 report['baseline_parameters']=arrays('baseline-parameters',parameters);report['direction']=arrays('complete-incoming-direction',direction);report['parameter_direction']=arrays('parameter-direction',pdirection);report['rounding']=rounding;report['active_fields']=[n for n,v in direction.items() if np.any(v!=0)];report['active_parameters']=[n for n,v in pdirection.items() if np.any(v!=0)]
 active_variables={n:jnp.asarray(direction[n]) for n in start.variables.fields() if n in report['active_fields']};active_diagnostics={name:{n:jnp.asarray(direction['diagnostic_'+name+'_'+n]) for n in d.fields() if 'diagnostic_'+name+'_'+n in report['active_fields']} for name,d in start.diagnostics.items()};active_parameters={n:jnp.asarray(pdirection[n]) for n in report['active_parameters']}
 def initial(z):
  carry=prepared.replace_variables(start,**{n:start.variables.get(n)+z*v for n,v in active_variables.items()});ds=dict(carry.diagnostics)
  for name,changes in active_diagnostics.items():
   if changes:
    d=copy.copy(ds[name])
    with d.unlock():d.update({n:ds[name].get(n)+z*v for n,v in changes.items()})
    ds[name]=d
  return carry._replace(diagnostics=ds),{n:parameters[n]+z*active_parameters[n] if n in active_parameters else parameters[n] for n in parameters}
 zero=jnp.asarray(0.,dtype=jnp.float64);c,p=initial(zero);compare(c,report['incoming_cast']);assert all(np.array_equal(np.asarray(p[n]),p0[n].astype(np.float64)) for n in p)
 def response(z):
  carry,p=initial(z);observations=[];endpoints=[]
  for _ in range(2):carry,_=prepared.step(carry,parameters=p);observations.append(ocean.observe(carry));endpoints.append(carry)
  return jnp.stack(observations),tuple(endpoints)
 report['stage']='two-step-JVP';report['timestep_JVP_requested']=2;save();began=time.perf_counter();primal,tangent=jax.jvp(response,(zero,),(jnp.asarray(1.,dtype=jnp.float64),));jax.block_until_ready((primal,tangent));report['timing']['two-step-JVP']=time.perf_counter()-began;report['timestep_JVP_completed']=2;report['products']=arrays('observation-products',dict(baseline=primal[0],tangent=tangent[0]));report['endpoints']=[]
 for i,(base,differential) in enumerate(zip(primal[1],tangent[1],strict=True)):
  prepared.check_status(base);assert all(np.isfinite(np.asarray(v)).all() for v in payload(base).values());floating=payload(differential,True);assert set(floating)==set(direction) and all(np.isfinite(np.asarray(v)).all() for v in floating.values());ordinary=read(pair['cases'][0]['steps'][i]['observation'])['values'];assert np.allclose(np.asarray(primal[0][i]),ordinary,rtol=1e-10,atol=1e-9),'existing primal observation budget'
  report['endpoints'].append(dict(day=i+1,primal=arrays('primal-end-'+str(i+1),payload(base)),tangent=arrays('tangent-end-'+str(i+1),floating)));save()
 report.update(status='measured',stage='finite_pair_JVP_complete',scope='Conditional straight line through actual saved incoming fullcarry pair, not annualwindgradient. Original-6e-6coordinate, no EOS/control reset. Baseline roundedtoF64; direction formed by63mantissasubtraction before rounding. Zero directions remain constant to avoid unrelatedgeometry derivatives. Two nativeJVPsteps only; LPpairordinary outputs reused. Independentgroup/source/localprediction audit required. No annual/model adoption or originalfailure clearance.')
except Exception as ex:report.update(status='failed',error=f'{type(ex).__name__}: {ex}',traceback=traceback.format_exc())
finally:
 jax.effects_barrier();save()
print(json.dumps({k:report.get(k) for k in ('status','stage','seconds','timestep_JVP_completed','error')}),flush=True)
if report['status']!='measured':raise SystemExit(1)
