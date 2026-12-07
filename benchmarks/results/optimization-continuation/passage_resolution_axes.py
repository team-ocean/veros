"""Separate horizontal and vertical passage refinement at a common timestep."""
import ast,copy,hashlib,json,os
from pathlib import Path
import gc,time,traceback
os.environ.update(JAX_PLATFORMS='cuda,cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION='0.65',XLA_FLAGS='--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1')
from benchmarks.ad_demos.baseline import configure
configure('gpu')
import jax
import numpy as np
from benchmarks.ad_demos import passage_response
from benchmarks.ad_demos.provenance import collect
from passage_pressure_override import install
root=Path(__file__).resolve().parent;spec_path=root/'passage-resolution-axes-specification.json';spec=json.loads(spec_path.read_text());directory=root/'passage-resolution-axes-gpu';directory.mkdir(exist_ok=False);started=time.perf_counter()
def ref(path):
 path=Path(path).resolve();return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def checked(item):
 assert ref(item['path'])['sha256']==item['sha256'];return Path(item['path'])
r=dict(status='running',producer=ref(__file__),specification=ref(spec_path),provenance=collect(dict(setup='passage_resolution_axes'),source_directory=directory/'sources'),checks=[],runs=[],ordinary_steps=0,AD_calls=0,optimized=False,completed_matrix_case=False)
def save():
 r['seconds']=time.perf_counter()-started;(directory/'result.json').write_text(json.dumps(r,indent=2)+'\n')
def check(name,passed,detail):
 r['checks'].append(dict(name=name,passed=bool(passed),detail=detail));save();assert passed,name
def snapshot(label,vs):
 path=directory/(label+'.npz');np.savez_compressed(path,**{name:np.asarray(value) for name,value in vs.items()});return ref(path)
def factory():
 source=Path(passage_response.__file__);tree=ast.parse(source.read_text());original=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='simulation');modified=copy.deepcopy(original)
 modified.args.kwonlyargs.append(ast.arg(arg='vertical_refinement'));modified.args.kw_defaults.append(ast.Constant(value=None))
 index=next(i for i,x in enumerate(modified.body) if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and x.targets[0].id=='layer')
 added=ast.parse('''
if vertical_refinement is None:
    vertical_refinement = refinement
if vertical_refinement not in (1, 2, 4):
    raise ValueError('Use vertical refinement 1, 2 or 4')
''').body
 modified.body[index:index]=added
 replacements={'LAYER_M / refinement':'LAYER_M / vertical_refinement','NZ * r':'NZ * vertical_refinement'}
 class Replace(ast.NodeTransformer):
  def __init__(self,mapping):self.mapping={ast.dump(ast.parse(a,mode='eval').body):ast.parse(b,mode='eval').body for a,b in mapping.items()};self.count=0
  def visit_BinOp(self,node):
   key=ast.dump(node)
   if key in self.mapping:self.count+=1;return copy.deepcopy(self.mapping[key])
   return self.generic_visit(node)
 transform=Replace(replacements);modified=transform.visit(modified);assert transform.count==3
 restored=Replace({b:a for a,b in replacements.items()}).visit(copy.deepcopy(modified));restored.args.kwonlyargs.pop();restored.args.kw_defaults.pop();del restored.body[index:index+2];assert ast.dump(restored)==ast.dump(original)
 text=ast.fix_missing_locations(ast.Module(body=[modified],type_ignores=[]));path=directory/'independent_resolution_setup.py';path.write_text(ast.unparse(text)+'\n');namespace=dict(vars(passage_response));exec(compile(text,str(path),'exec'),namespace)
 r['setup_transform']=dict(original=ref(source),variant=ref(path),changed_dimensions_only=True,restored_AST_identical=True);return namespace['simulation']
save()
try:
 r['pressure_override']=install(directory);simulation=factory();parent=json.loads(checked(spec['reference']).read_text());assert parent['status']=='measured'
 for name,digest in parent['provenance']['source_sha256'].items():assert ref(name)['sha256']==digest,name
 reference=next(x for x in parent['runs'] if x['label']=='refined-4');assert reference['dt_seconds']==75
 # A setup-only exact replay binds reuse of the existing 4x4 forward response.
 model=simulation(refinement=4,vertical_refinement=4,time_refinement=4)
 with np.load(checked(reference['initial'])) as a:
  exact=[dict(field=name,bitwise=bool(np.array_equal(np.asarray(value),a[name]))) for name,value in model.state.variables.items()]
 check('reused 4x4 full initial carry',len(exact)==93 and all(x['bitwise'] for x in exact),exact)
 r['reference']=dict(parent=spec['reference'],run=reference);del model;jax.clear_caches();gc.collect()
 for horizontal,vertical in ((2,2),(2,4),(4,2)):
  model=simulation(refinement=horizontal,vertical_refinement=vertical,time_refinement=4);prepared=model.prepare_integrator(record_diagnostics=(),checkpoint=True);carry=prepared.pack(model.state);vs=carry.variables
  volume=np.asarray(vs.area_t[2:-2,2:-2,None]*vs.dzt*vs.hfacT[2:-2,2:-2]);initial=np.array([np.sum(np.asarray(getattr(vs,n)[2:-2,2:-2,:,vs.tau])*volume) for n in ('temp','salt')]);label=f'h{horizontal}-v{vertical}'
  row=dict(label=label,horizontal_refinement=horizontal,vertical_refinement=vertical,dt_seconds=75,settings=dict(model.state.settings.items()),initial=snapshot(label+'-initial',vs),initial_inventory=initial.tolist(),samples=[]);r['runs'].append(row);save()
  for index in range(192):
   previous=carry.variables.psi[...,carry.variables.tau];carry,_=prepared.step(carry);prepared.check_status(carry);r['ordinary_steps']+=1;assert r['ordinary_steps']<=576
   cvs=carry.variables
   u=np.asarray(cvs.u[2:-2,2:-2,:,cvs.tau]);v=np.asarray(cvs.v[2:-2,2:-2,:,cvs.tau]);w=np.asarray(cvs.w[2:-2,2:-2,:,cvs.tau]);wet=np.asarray(cvs.maskW[2:-2,2:-2]);dz=np.asarray(cvs.dzt)*np.where(wet,np.asarray(cvs.hfacT[2:-2,2:-2]),1)
   cfl=max(float(np.max(abs(u)/np.asarray(cvs.dxt[2:-2,None,None]))),float(np.max(abs(v)/np.asarray(cvs.dyt[None,2:-2,None]))),float(np.max(abs(w)*wet/dz)))*75;assert cfl<=.5 and np.isfinite(cfl)
   if index+1 not in (1,2,48,96,192):continue
   inventory=np.array([np.sum(np.asarray(getattr(cvs,n)[2:-2,2:-2,:,cvs.tau])*volume) for n in ('temp','salt')]);drift=abs((inventory-initial)/initial);assert drift.max()<=1e-12
   flow=np.asarray(passage_response.diagnostics(cvs,refinement=horizontal,dt_seconds=75,previous_pressure=previous));balance=abs(flow[2]+flow[4]);assert balance<=1e-5*max(flow[0],flow[1],abs(flow[4]),1e-6)
   row['samples'].append(dict(step=index+1,flow_sv=flow.tolist(),CFL=cfl,inventory_relative_drift=drift.tolist()));save()
  row.update(endpoint=snapshot(label+'-endpoint',carry.variables),flow_sv=row['samples'][-1]['flow_sv']);save();del model,prepared,carry,vs,cvs;jax.clear_caches();gc.collect()
 flows={(x['horizontal_refinement'],x['vertical_refinement']):np.asarray(x['flow_sv'])[[0,1,3]] for x in r['runs']};flows[4,4]=np.asarray(reference['flow_sv'])[[0,1,3]]
 comparisons=[]
 for axis,left,right in [('horizontal',(2,2),(4,2)),('horizontal',(2,4),(4,4)),('vertical',(2,2),(2,4)),('vertical',(4,2),(4,4))]:
  error=abs((flows[left]-flows[right])/flows[right]);comparisons.append(dict(axis=axis,left=list(left),right=list(right),relative_errors=error.tolist(),original_ten_percent_screen=bool(np.all(error<=.1))))
 r.update(status='measured',comparisons=comparisons,decision='Attribute spatial dependence to measured refinement axes only. Preserve failed all-axis gates; no optimum, continuum transport or unique physical mechanism is established.')
except Exception as error:r.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
finally:r['device_memory']=jax.devices('gpu')[0].memory_stats();save()
print(json.dumps(dict(status=r['status'],seconds=r['seconds'])),flush=True)
