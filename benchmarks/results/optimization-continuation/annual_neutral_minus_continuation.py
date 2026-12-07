"""Reconstruct actual neutral-stencil activity for the failed annual tiny pair."""
import ast,copy,hashlib,importlib,json,os
from pathlib import Path
import time,traceback,zipfile
os.environ.update(JAX_PLATFORMS='cuda,cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION='0.65',XLA_FLAGS='--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1')
from benchmarks.ad_demos.baseline import configure
configure('gpu')
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES
from veros.routines import tracing_context
root=Path(__file__).resolve().parent;sp=root/'annual-neutral-minus-continuation-specification.json';spec=json.loads(sp.read_text());directory=root/'annual-neutral-minus-continuation-gpu';directory.mkdir(exist_ok=False);started=time.perf_counter()
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
parent=json.loads(checked(spec['parent']).read_text());scales=json.loads(checked(spec['scales']).read_text());compat=json.loads(checked(spec['source_compatibility']).read_text())
for name,digest in parent['provenance']['source_sha256'].items():
 current=ref(name)['sha256']
 if current!=digest:
  assert name=='benchmarks/ad_demos/triage.py' and current==compat['current_allowed_sources'][name]
  assert any(x['archived_sha256']==digest and x['restored_AST_identical'] for x in compat['comparisons'])
config=dict(parent['config'],artifact_directory=str(directory));r=dict(status='running',stage='setup',producer=ref(__file__),specification=ref(sp),parent=spec['parent'],scales=spec['scales'],provenance=collect(config,source_directory=directory/'sources'),checks=[],trajectories=[],new_forward_steps=0,neutral_probe_calls=0,AD_calls=0,physical_model_changed=False,noisy_fit_performed=False)
def save():
 r['seconds']=time.perf_counter()-started;(directory/'result.json').write_text(json.dumps(r,indent=2)+'\n')
def arrays(label,**values):
 p=directory/(label+'.npz');np.savez_compressed(p,**values);return ref(p)
def check(name,passed,detail):
 r['checks'].append(dict(name=name,passed=bool(passed),detail=detail));save();assert passed,name

def observer():
 module=importlib.import_module('veros.core.isoneutral.isoneutral');source=Path(module.__file__);tree=ast.parse(source.read_text());original=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='isoneutral_diffusion_pre');changed=copy.deepcopy(original);changed.name='observe_neutral_pre'
 class Capture(ast.NodeTransformer):
  def visit_Call(self,node):
   if isinstance(node.func,ast.Name) and node.func.id=='neutral_slope':node.func.id='_capture_slope'
   return self.generic_visit(node)
 changed=Capture().visit(changed)
 helper=ast.parse('''
_probe_inputs = []
def _capture_slope(horizontal, vertical, zero_nonstable=False):
    _probe_inputs.append((horizontal, vertical))
    return neutral_slope(horizontal, vertical, zero_nonstable=zero_nonstable)
''').body
 changed.body[2:2]=helper
 assert isinstance(changed.body[-1],ast.Return)
 old_return=copy.deepcopy(changed.body[-1].value);changed.body[-1].value=ast.Tuple(elts=[old_return,ast.Call(func=ast.Name(id='tuple',ctx=ast.Load()),args=[ast.Name(id='_probe_inputs',ctx=ast.Load())],keywords=[])],ctx=ast.Load())
 restored=copy.deepcopy(changed);restored.name=original.name;del restored.body[2:4];restored.body[-1].value=copy.deepcopy(original.body[-1].value)
 class Restore(ast.NodeTransformer):
  def visit_Call(self,node):
   if isinstance(node.func,ast.Name) and node.func.id=='_capture_slope':node.func.id='neutral_slope'
   return self.generic_visit(node)
 restored=Restore().visit(restored);assert ast.dump(restored)==ast.dump(original)
 tree=ast.fix_missing_locations(ast.Module(body=[changed],type_ignores=[]));p=directory/'neutral_input_observer.py';p.write_text(ast.unparse(tree)+'\n');ns=dict(vars(module));exec(compile(tree,str(p),'exec'),ns)
 r['observer']=dict(original=ref(source),source=ref(p),restored_AST_identical=True,inserted_in_native_step=False);return ns['observe_neutral_pre']

def host_inputs(inputs):
 return [(np.array(np.asarray(h),copy=True),np.array(np.asarray(v),copy=True)) for h,v in inputs]

def masks(inputs):
 stable=np.concatenate([(v<0).reshape(-1) for h,v in inputs]);nonzero=np.concatenate([(h!=0).reshape(-1) for h,v in inputs]);return np.packbits(stable),np.packbits(nonzero)

save()
writer=None
try:
 observe=observer();ocean=ResearchOcean(dict(config,spinup_steps=0),CASES['calibration_trajectory'])
 with np.load(checked(parent['prepared_state'])) as a:ocean.initial=ocean.prepared.replace_variables(ocean.initial,**{name:jnp.asarray(a[name]) for name in a.files})
 provider=Response(ocean,jnp.array([8,9,4]),config).finite_provider()
 with np.load(checked(parent['linearization'])) as a:old_baseline=a['values']
 sample=next(x for x in scales['derivative_samples'] if x['control']==1 and x['epsilon']==1e-6)
 with np.load(checked(sample['arrays'])) as a:old={n:a[n].copy() for n in ('plus','minus')}
 partial=json.loads(checked(spec['partial']).read_text())
 check('prior baseline and positive coverage', [x['label'] for x in partial['trajectories']]==['baseline','plus'] and all(x['passed'] for x in partial['checks']), spec['partial'])
 with np.load(checked(partial['trajectories'][0]['arrays'])) as a:
  baseline_stable=a['stable'];baseline_nonzero=a['horizontal_nonzero']
 baseline_frames=checked(partial['baseline_tracer_frames'])
 r['prior_partial_report']=spec['partial']
 r['reused_baseline_tracer_frames']=partial['baseline_tracer_frames']
 for label,amplitude in (('minus',-1e-6),):
  r['stage']=label;carry,parameters=provider.controls(jnp.asarray([0.,amplitude,0.]),0,0);stable_records=[];nonzero_records=[];counts=[];relevant_counts=[];first=None;observed=[];bitwise=True;max_abs_error=0.;min_stable=[]
  if label=='baseline':writer=zipfile.ZipFile(baseline_frames,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1)
  for index in range(360):
   before=carry;state=ocean.prepared._make_state(before.variables,parameters)
   with tracing_context(),state.variables.unlock():coefficients,inputs=observe(state)
   inputs=host_inputs(inputs);r['neutral_probe_calls']+=1;assert len(inputs)==16
   shapes=[list(h.shape) for h,v in inputs];size=sum(h.size for h,v in inputs)
   packed,nonzero=masks(inputs);stable_records.append(packed);nonzero_records.append(nonzero)
   active=[abs(v[v<0]).min() for h,v in inputs if np.any(v<0)];min_stable.append(float(min(active)))
   if label=='baseline':
    for name in ('temp','salt'):
     with writer.open(f'{name}-{index:03d}.npy','w',force_zip64=True) as stream:np.lib.format.write_array(stream,np.asarray(getattr(before.variables,name)[...,before.variables.tau]),allow_pickle=False)
    changed=np.zeros(size,dtype=bool);relevant=changed
   else:
    changed=np.unpackbits(packed^baseline_stable[index],count=size).astype(bool)
    alive=np.unpackbits(nonzero|baseline_nonzero[index],count=size).astype(bool);relevant=changed&alive
   counts.append(int(changed.sum()));relevant_counts.append(int(relevant.sum()))
   if relevant.any() and first is None:
    # Reconstruct the same frozen baseline tracer inputs at this relative step.
    with np.load(baseline_frames) as a:temp,salt=a[f'temp-{index:03d}'],a[f'salt-{index:03d}']
    old_vars=ocean.prepared.replace_variables(before,temp=before.variables.temp.at[...,before.variables.tau].set(temp),salt=before.variables.salt.at[...,before.variables.tau].set(salt))
    old_state=ocean.prepared._make_state(old_vars.variables,parameters)
    with tracing_context(),old_state.variables.unlock():_,old_inputs=observe(old_state)
    old_inputs=host_inputs(old_inputs);r['neutral_probe_calls']+=1
    payload={}
    for i,((h,v),(bh,bv)) in enumerate(zip(inputs,old_inputs)):payload.update({f'horizontal_{i}':h,f'vertical_{i}':v,f'baseline_horizontal_{i}':bh,f'baseline_vertical_{i}':bv})
    first=dict(relative_step=index+1,input_iteration=int(before.variables.itt),relevant_stencil_changes=int(relevant.sum()),arrays=arrays(label+'-first-change',**payload))
   carry,_=ocean.prepared.step(before,parameters=parameters);ocean.prepared.check_status(carry);r['new_forward_steps']+=1;assert r['new_forward_steps']<=360
   for name,value in coefficients._asdict().items():
    left,right=np.asarray(value),np.asarray(getattr(carry.variables,name));bitwise &= bool(np.array_equal(left,right));max_abs_error=max(max_abs_error,float(np.max(abs(left-right))));assert np.allclose(left,right,rtol=1e-10,atol=1e-9),name
   if index+1 in (120,240,360):observed.append(np.asarray(provider.observe(carry)));save()
   if label=='baseline':assert baseline_frames.stat().st_size<=512*2**20
  if label=='baseline':writer.close();writer=None;baseline_stable=np.stack(stable_records);baseline_nonzero=np.stack(nonzero_records);r['baseline_tracer_frames']=ref(baseline_frames)
  values=np.stack(observed);expected=old_baseline if label=='baseline' else old[label]
  row=dict(label=label,amplitude=amplitude,arrays=arrays(label,stable=np.stack(stable_records),horizontal_nonzero=np.stack(nonzero_records),shapes=np.asarray(shapes),values=values,minimum_stable_abs_vertical=np.asarray(min_stable)),changed_stencil_steps=sum(counts),relevant_changed_stencil_steps=sum(relevant_counts),per_step_changes=counts,per_step_relevant_changes=relevant_counts,first_relevant_change=first,all_coefficient_fields_bitwise=bitwise,maximum_absolute_coefficient_difference=max_abs_error);r['trajectories'].append(row)
  check(label+' original annual response bitwise',np.array_equal(values,expected),float(np.max(abs(values-expected))))
 r.update(status='measured',stage='complete',neutral_activity_identical=not any(x['relevant_changed_stencil_steps'] for x in partial['trajectories']+r['trajectories']),decision='Reuse of completed baseline/positive plus this missing negative response reconstructs the original tiny pair. Reconstructed neutral stable predicates are a separate diagnostic from Nsqr convection. Coefficient parity and original response replay bound observer scope; a changed predicate remains a candidate, not a remedy or physical adoption. Preserve the original Taylor failure.')
except Exception as error:r.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:
 if writer is not None:writer.close()
 r['device_memory']=jax.devices('gpu')[0].memory_stats();save()
print(json.dumps(dict(status=r['status'],stage=r['stage'],seconds=r['seconds'])),flush=True)
