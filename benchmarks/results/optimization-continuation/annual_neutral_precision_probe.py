"""Evaluate archived neutral inputs with independent extended arithmetic."""
import ast,hashlib,json,types
from pathlib import Path
import time
import numpy as np
root=Path(__file__).resolve().parent;sp=root/'annual-neutral-precision-specification.json';spec=json.loads(sp.read_text());directory=root/'annual-neutral-precision-cpu';directory.mkdir(exist_ok=False);started=time.perf_counter()
def ref(p):
 p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
partial=json.loads(checked(spec['partial']).read_text());parent=json.loads(checked(spec['parent']).read_text());baseline=next(x for x in partial['trajectories'] if x['label']=='baseline');assert len(partial['checks'])>=1 and partial['checks'][0]['passed'];assert json.loads(checked(spec['partial_guard']).read_text())['status']=='resource_stop'
for name in ('veros/core/density/gsw.py','veros/core/isoneutral/isoneutral.py'):
 assert ref(name)['sha256']==parent['provenance']['source_sha256'][name]
assert np.finfo(np.longdouble).nmant>np.finfo(float).nmant
with np.load(checked(parent['prepared_state'])) as a:prepared={key:a[key].copy() for key in a.files}
with np.load(checked(baseline['arrays'])) as a:
 selected=sorted(set([0,119,239,359,int(np.argmin(a['minimum_stable_abs_vertical']))]));packed_masks=a['stable'].copy();shapes=a['shapes'];size=int(sum(np.prod(shape) for shape in shapes))
settings=types.SimpleNamespace(**parent['settings']);assert settings.eq_of_state_type==5 and not settings.enable_partial_cells
# Retain the original Python float constants while evaluating operations at
# NumPy float64 or longdouble precision. This changes no literal coefficient.
gsw_tree=ast.parse(Path('veros/core/density/gsw.py').read_text());gsw_tree.body=[x for x in gsw_tree.body if not isinstance(x,(ast.Import,ast.ImportFrom))]
for node in gsw_tree.body:
 if isinstance(node,ast.FunctionDef):node.decorator_list=[]
gsw_namespace=dict(npx=np,safe_sqrt=np.sqrt,runtime_settings=types.SimpleNamespace(pyom_compatibility_mode=False));exec(compile(ast.fix_missing_locations(gsw_tree),'<archived-gsw-numpy>','exec'),gsw_namespace)
original=ast.parse(Path('veros/core/isoneutral/isoneutral.py').read_text());helpers=[node for node in original.body if isinstance(node,ast.FunctionDef) and node.name in ('dm_taper','neutral_slope')]
for node in helpers:node.decorator_list=[]
observed_tree=ast.parse(checked(partial['observer']['source']).read_text());observed_tree.body[0].decorator_list=[]
shape=prepared['temp'].shape[:3];dimensions=dict(xt=shape[0],xu=shape[0],yt=shape[1],yu=shape[1],zt=shape[2],zw=shape[2])
def evaluate(temp,salt,dtype):
 variables={name:(value.astype(dtype) if np.issubdtype(value.dtype,np.floating) else value.copy()) for name,value in prepared.items()};tau=int(variables['tau'])
 variables['temp'][...,tau]=temp;variables['salt'][...,tau]=salt;state=types.SimpleNamespace(variables=types.SimpleNamespace(**variables),settings=settings,dimensions=dimensions)
 def update(array,index,value):
  out=array.copy();out[index]=value;return out
 def add(array,index,value):
  out=array.copy();out[index]+=value;return out
 density=types.SimpleNamespace(get_drhodT=lambda state,s,t,p:gsw_namespace['gsw_drhodT'](s,t,p),get_drhodS=lambda state,s,t,p:gsw_namespace['gsw_drhodS'](s,t,p))
 namespace=dict(npx=np,stable_divide=np.divide,allocate=lambda dims,axes:np.zeros(tuple(dimensions[name] for name in axes),dtype=dtype),update=update,update_add=add,at=np.index_exp,density=density,KernelOutput=lambda **kwargs:kwargs)
 exec(compile(ast.fix_missing_locations(ast.Module(body=helpers,type_ignores=[])),'<neutral-helpers-numpy>','exec'),namespace)
 exec(compile(ast.fix_missing_locations(observed_tree),'<neutral-observer-numpy>','exec'),namespace)
 return namespace['observe_neutral_pre'](state)
rows=[]
with np.load(checked(partial['baseline_tracer_frames'])) as archive:
 for step in selected:
  temp,salt=archive[f'temp-{step:03d}'],archive[f'salt-{step:03d}'];double,inputs64=evaluate(temp,salt,np.float64);extended,inputs80=evaluate(temp,salt,np.longdouble)
  h64=np.concatenate([h.ravel() for h,v in inputs64]);v64=np.concatenate([v.ravel() for h,v in inputs64]);h80=np.concatenate([h.ravel() for h,v in inputs80]);v80=np.concatenate([v.ravel() for h,v in inputs80])
  native_mask=np.unpackbits(packed_masks[step],count=size).astype(bool);assert v64.size==v80.size==size
  field_errors={name:float(np.max(abs(double[name].astype(np.longdouble)-extended[name]))) for name in double}
  relevant=(h64!=0)|(h80!=0);switches=(v64<0)!=(v80<0)
  payload=directory/f'step-{step:03d}.npz';np.savez_compressed(payload,**{'double_'+name:value for name,value in double.items()},**{'extended_'+name:value for name,value in extended.items()})
  rows.append(dict(relative_step=step+1,input_iteration=360+step,double_vs_extended_sign_differences=int(switches.sum()),relevant_sign_differences=int(np.sum(switches&relevant)),numpy_double_vs_reconstructed_JAX_sign_differences=int(np.sum((v64<0)!=native_mask)),numpy_extended_vs_reconstructed_JAX_sign_differences=int(np.sum((v80<0)!=native_mask)),maximum_absolute_horizontal_gradient_difference=float(np.max(abs(h64.astype(np.longdouble)-h80))),maximum_absolute_vertical_gradient_difference=float(np.max(abs(v64.astype(np.longdouble)-v80))),minimum_extended_stable_vertical=float(np.min(abs(v80[v80<0]))),maximum_absolute_coefficient_differences=field_errors,arrays=ref(payload)))
result=dict(status='measured',producer=ref(__file__),specification=ref(sp),partial=spec['partial'],parent=spec['parent'],sources=[ref('veros/core/density/gsw.py'),ref('veros/core/isoneutral/isoneutral.py'),partial['observer']['source']],mantissa_bits=dict(double=int(np.finfo(float).nmant),extended=int(np.finfo(np.longdouble).nmant)),frames=rows,new_ocean_steps=0,AD_calls=0,seconds=time.perf_counter()-started,decision='Independent NumPy arithmetic compares neutral conditioning at selected archived baseline inputs only. Sign/coefficient differences are numerical diagnostics, not a resolved annual error bound, remedy, inference admission or physical-model adoption.')
(directory/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
