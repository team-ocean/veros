"""Full perturbation statistics case, reusing only identical physical-map evidence."""
from pathlib import Path
import hashlib, json, time, traceback
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import numpy as np
from veros.adjustment import ImplicitResponse
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.research import run
root=Path(__file__).parent/'statistics-perturbation';root.mkdir(exist_ok=True)
path=root/'result.json';assert not path.exists()
config=dict(setup='adjusted_basin',physics='fixed',mode='study',steps=None,spinup_steps=0,neutral_policy='nonstable',ram_checkpoints=64,disk_checkpoints=0,device='cpu',artifact_directory=str(root))
started=time.perf_counter(); provenance=collect(config,source_directory=root/'sources')
parent=root.parent/'statistics-sensitivity/result.json';prior=json.loads(parent.read_text())
assert prior['status']=='passed' and all(c['passed'] for c in prior['checks'])
# Fingerprint the physical map and response construction. Analysis drivers do not define the cached operator.
def numeric_sources(p):return {k:v for k,v in p['source_sha256'].items() if k.startswith('veros/') or k in ('benchmarks/ad_demos/research_ocean.py','benchmarks/ad_demos/adjusted_basin.py','benchmarks/ad_demos/responses.py')}
# The two current source changes are outside this fixed-geometry numerical map.
import zipfile
from benchmarks.ad_demos.research import control_indices
from benchmarks.ad_demos.matrix import CASES
current_sources=numeric_sources(provenance);old_sources=numeric_sources(prior['provenance'])
assert set(current_sources)==set(old_sources)
differences={name for name in current_sources if current_sources[name]!=old_sources[name]}
assert differences=={'veros/remapping.py','veros/integration.py'}
assert not set(control_indices(CASES['perturbation_statistics'])) & {12,13,14,15}
with zipfile.ZipFile(prior['provenance']['source_snapshot']) as archive:
 old_integration=archive.read('veros/integration.py')
 assert hashlib.sha256(old_integration).hexdigest()==old_sources['veros/integration.py']
 old_message=b'vertical grid violates positive widths, fixed depth, or fixed-topology bounds'
 new_message=b'vertical grid violates positive widths or staggered spacings, fixed depth, or fixed-topology bounds'
 assert old_integration.count(old_message)==1
 assert old_integration.replace(old_message,new_message)==Path('veros/integration.py').read_bytes()
cache_source_equivalence=dict(exact_other_numeric_sources=True,
 integration_change='Only the host failure-code-5 message differs, verified against archived bytes.',
 remapping_change='The vertical-grid transform is not called by nongeometry controls; partial cells and tracer closures are excluded below.',
 changed_source_files=sorted(differences))
assert provenance['versions']==prior['provenance']['versions'] and provenance['runtime']==prior['provenance']['runtime']
report=dict(status='running',demo='perturbation_statistics',config=config,provenance=provenance,probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent_report=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),root_reuses=[],forward_reuses=[],forward_evaluations=[],root_snapshots={})
report['cache_source_equivalence']=cache_source_equivalence
checks=Checks();engines=[]
def save():
 report.update(seconds=time.perf_counter()-started,checks=checks.items,metrics=checks.metrics);write_result(path,report)
checks.on_update=save;save()
candidates=[]
for key,reference in prior['root_snapshots'].items():
 snapshot=Path(reference['path']);assert hashlib.sha256(snapshot.read_bytes()).hexdigest()==reference['sha256']
 with np.load(snapshot) as data:candidates.append((key,{k:data[k] for k in data.files},reference))
original_solve=ImplicitResponse.solve;original_forward=Response.forward_statistics
original_jvp=ImplicitResponse.jvp
product_cache={}
report['jvp_reuses']=[]
def fingerprint(array):
 array=np.asarray(array)
 return (array.shape,array.dtype.str,hashlib.sha256(array.tobytes()).hexdigest())
def jvp(self,inputs,direction):
 state=self._state(inputs)
 key=(self,fingerprint(inputs),fingerprint(state),fingerprint(direction))
 if key in product_cache:
  report['jvp_reuses'].append(dict(inputs_sha256=key[1][2],state_sha256=key[2][2],direction_sha256=key[3][2]))
  save()
  return product_cache[key].copy()
 value=original_jvp(self,inputs,direction)
 product_cache[key]=np.asarray(value).copy()
 return value
ImplicitResponse.jvp=jvp

def persist(result):
 key=hashlib.sha256(result['inputs'].tobytes()).hexdigest();name=root/('root-'+key+'.npz')
 if not name.exists():np.savez_compressed(name,**{k:result[k] for k in ('state','inputs','initial_state','observations')})
 report['root_snapshots'][key]=dict(path=str(name),sha256=hashlib.sha256(name.read_bytes()).hexdigest(),metadata={k:v for k,v in result.items() if k not in ('state','inputs','initial_state','observations')})

def solve(self,inputs):
 inputs=np.asarray(inputs);key=hashlib.sha256(inputs.tobytes()).digest()
 if self not in engines:engines.append(self)
 if key not in self.cache:
  adapter=self.mapping.__self__
  assert not adapter.prepared._template.settings.enable_partial_cells
  assert adapter.prepared._tracer_closure is None
  initial=np.asarray(self.initial(inputs))
  for identifier,old,reference in candidates:
   if not (np.array_equal(inputs,old['inputs']) and np.array_equal(initial,old['initial_state'])):continue
   # Changed starts are independently solved in this case.
   if identifier!=next(iter(prior['root_snapshots'])):continue
   residual=self.norm(old['state']-np.asarray(self.mapping(old['state'],inputs)))
   observations=np.asarray(self.observe(old['state'],inputs))
   expected_observations=old['observations']
   if observations.shape!=expected_observations.shape:
    assert expected_observations.shape==(12,20) and observations.shape==(6,20)
    assert len(self.mapping.__self__.phases)==6
    expected_observations=expected_observations[::2]
    report['baseline_phase_subset_reuse']=dict(parent_phase_count=12,current_phase_count=6,parent_indices=list(range(0,12,2)),same_physical_period=True)

   if residual<self.tolerance*.1 and np.allclose(observations,expected_observations,rtol=1e-11,atol=1e-11):
    self.cache[key]=dict(reference['metadata'],state=old['state'].copy(),inputs=inputs.copy(),initial_state=initial.copy(),warm_start=True,observations=observations,residual=residual,converged=True,stopping='verified_saved_state',iterations=0,residual_history=[residual],newton_solves=[])
    self.last_stability=reference['metadata']['stability_solver']
    report['root_reuses'].append(dict(parent_snapshot=reference['path'],sha256=reference['sha256'],current_residual=residual,same_inputs=True,same_initial_coordinates=True,diagnostics_reused=True));save()
   break
 result=original_solve(self,inputs)
 if result['converged']:persist(result)
 save();return result
ImplicitResponse.solve=solve

def forward(self,z,*,seed=0,doubled=False,realized=False):
 settings=checks.metrics['model_settings'];full=np.asarray(self.full(z));thresholds=np.asarray(self.thresholds)
 request=dict(full_controls=full.tolist(),seed=seed,doubled=doubled,realized=realized,thresholds=thresholds.tolist(),window_steps=self.window_steps,burnin_steps=self.burnin_steps,n_windows=self.windows*(2 if doubled else 1))
 for index,old in enumerate(report['forward_evaluations']):
  if all(old[k]==v for k,v in request.items()):
   report['forward_reuses'].append(dict(current_row=index,request=request));save();return np.asarray(old['statistics'])
 if settings==prior['metrics']['model_settings']:
  for index,old in enumerate(prior['forward_evaluations']):
   if all(old[k]==v for k,v in request.items()):
    report['forward_reuses'].append(dict(parent_row=index,request=request));save();return np.asarray(old['statistics'])
 begin=time.perf_counter();values=np.asarray(original_forward(self,z,seed=seed,doubled=doubled,realized=realized));report['forward_evaluations'].append(dict(**request,statistics=values.tolist(),seconds=time.perf_counter()-begin));save();return values
Response.forward_statistics=forward
try:
 run('perturbation_statistics',config,checks)
 report['status']='passed' if all(c['passed'] for c in checks.items) else 'failed'
 report['completed_case']=True
except Exception as error:report.update(status='error',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
for engine in engines:
 for result in engine.cache.values():
  if result['converged']:persist(result)
report['scope']='Full perturbation_statistics task on the declared forced dissipative basin study. Exact baseline state/certificate reuse with current residual and aligned phase-subset checks; all ordinary forward requests retain original ten-year-window budgets. Identical within-run forward requests and JVPs are memoized with complete input/state/direction keys; checked physical-map source equivalence and identical inputs/runtime for cached baseline diagnostics and independently solved changed starts. No global or chaotic estimator acceptance.'
save()
