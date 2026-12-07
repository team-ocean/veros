"""Full six-control statistics sensitivity case with reusable root and forward records."""
from pathlib import Path
import hashlib,json,time,traceback
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import numpy as np
from veros.adjustment import ImplicitResponse
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.research import run
root=Path(__file__).parent/'statistics-sensitivity';root.mkdir(exist_ok=True)
path=root/'result.json';assert not path.exists()
config=dict(setup='adjusted_basin',physics='fixed',mode='study',steps=None,spinup_steps=0,neutral_policy='nonstable',ram_checkpoints=64,disk_checkpoints=0,device='cpu',artifact_directory=str(root))
started=time.perf_counter();report=dict(status='running',demo='sensitivity_statistics',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),root_reuses=[],forward_evaluations=[],root_snapshots={});checks=Checks();engines=[]
parent=Path(__file__).parent/'periodic-moments/root.json';prior=json.loads(parent.read_text());assert prior['status']=='passed'
snapshot=Path(prior['root_snapshot']['path']);assert hashlib.sha256(snapshot.read_bytes()).hexdigest()==prior['root_snapshot']['sha256']
with np.load(snapshot) as data:old={k:data[k] for k in data.files}
report['candidate_root']=dict(path=str(snapshot),sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),parent=str(parent),parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),reuse_policy='Only exact ordinary inputs and initial coordinates qualify. Recompute the current full-state residual and raw phase observations; refresh all stability and sensitivity diagnostics on current code. Changed-start solves remain independent.')
def save():
 report.update(seconds=time.perf_counter()-started,checks=checks.items,metrics=checks.metrics);write_result(path,report)
checks.on_update=save;save()
original_solve=ImplicitResponse.solve
original_forward=Response.forward_statistics

def persist(engine,result):
 key=hashlib.sha256(result['inputs'].tobytes()).hexdigest();name=root/('root-'+key+'.npz')
 if not name.exists():np.savez_compressed(name,**{k:result[k] for k in ('state','inputs','initial_state','observations')})
 report['root_snapshots'][key]=dict(path=str(name),sha256=hashlib.sha256(name.read_bytes()).hexdigest(),metadata={k:v for k,v in result.items() if k not in ('state','inputs','initial_state','observations')})

def solve(self,inputs):
 inputs=np.asarray(inputs);key=hashlib.sha256(inputs.tobytes()).digest()
 if self not in engines:engines.append(self)
 if key not in self.cache and np.array_equal(inputs,old['inputs']) and np.array_equal(np.asarray(self.initial(inputs)),old['initial_state']):
  residual=self.norm(old['state']-np.asarray(self.mapping(old['state'],inputs)))
  observations=np.asarray(self.observe(old['state'],inputs))
  if residual<self.tolerance*.1 and np.allclose(observations,old['observations'],rtol=1e-11,atol=1e-11):
   self.cache[key]=dict(state=old['state'].copy(),inputs=inputs.copy(),initial_state=old['initial_state'].copy(),warm_start=True,observations=observations,residual=residual,converged=True,stopping='verified_saved_state',iterations=0,residual_history=[residual],newton_solves=[])
   report['root_reuses'].append(dict(current_residual=residual,same_inputs=True,same_initial_coordinates=True,diagnostics_reused=False));save()
 result=original_solve(self,inputs)
 if result['converged']:persist(self,result)
 save();return result
ImplicitResponse.solve=solve

def forward(self,z,*,seed=0,doubled=False,realized=False):
 values=np.asarray(original_forward(self,z,seed=seed,doubled=doubled,realized=realized))
 report['forward_evaluations'].append(dict(full_controls=np.asarray(self.full(z)).tolist(),seed=seed,doubled=doubled,realized=realized,thresholds=np.asarray(self.thresholds).tolist(),window_steps=self.window_steps,burnin_steps=self.burnin_steps,n_windows=self.windows*(2 if doubled else 1),statistics=values.tolist()))
 save();return values
Response.forward_statistics=forward
try:
 run('sensitivity_statistics',config,checks)
 report['status']='passed' if all(c['passed'] for c in checks.items) else 'failed'
except Exception as error:
 report.update(status='error',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
for engine in engines:
 for result in engine.cache.values():
  if result['converged']:persist(engine,result)
report['scope']='Full sensitivity_statistics task on the declared forced dissipative basin study configuration, six seasonal/mean forcing controls and original independent-ensemble gates. Global-ocean statistics are a separate configuration.'
save()
