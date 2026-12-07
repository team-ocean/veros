"""Full closure-statistics task with a checked frozen refined phase population."""
from pathlib import Path
import hashlib,json,time,traceback,math,zipfile
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax,jax.numpy as jnp,numpy as np
from veros.adjustment import ImplicitResponse
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.research import run
from benchmarks.ad_demos import tracer_reference
from benchmarks.ad_demos.triage import verify_continuation
root=Path(__file__).parent/'statistics-closure';root.mkdir(exist_ok=True);path=root/'result.json';assert not path.exists();start=time.perf_counter()
config=dict(setup='adjusted_basin',physics='fixed',mode='study',steps=None,spinup_steps=0,neutral_policy='nonstable',ram_checkpoints=64,disk_checkpoints=0,device='cpu',artifact_directory=str(root))
report=dict(status='running',demo='closure_statistics',config=config,provenance=collect(config,source_directory=root/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),root_snapshots={},forward_evaluations=[],frozen_reference_reuses=[]);checks=Checks();engines=[]
def save():report.update(seconds=time.perf_counter()-start,checks=checks.items,metrics=checks.metrics);write_result(path,report)
checks.on_update=save;save()
def reference(path):return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
parent=Path('benchmarks/results/optimization-m2/seasonal-closure-resume/reference.json');prior=json.loads(parent.read_text());assert prior['status']=='passed' and all(c['passed'] for c in prior['checks'])
continuation=verify_continuation(Path('benchmarks/results'), 'optimization-m2/analytic-reference-verification/closure_seasonal.json',['optimization-m2/seasonal-closure-resume/reference.json','optimization-m2/seasonal-closure-resume/audit.json']);assert continuation['valid']
report['frozen_reference_parent']=dict(**reference(parent),continuation=continuation)
metadata=prior['metrics']['refined_reference'];target_path=Path(prior['target_snapshot']['path']);assert reference(target_path)['sha256']==prior['target_snapshot']['sha256']
with np.load(target_path) as data:phases=np.asarray(data['target'])
assert phases.shape==(12,20)
old_dataset=Path(metadata['dataset']);assert reference(old_dataset)['sha256']==metadata['sha256']
with np.load(old_dataset) as data:old_data={k:data[k] for k in data.files}
with zipfile.ZipFile(prior['provenance']['source_snapshot']) as archive:
 assert all(hashlib.sha256(archive.read(k)).hexdigest()==v for k,v in prior['provenance']['source_sha256'].items())
audit=metadata['adjusted_responses'][0]
assert audit['response']=='seasonal' and audit['heldout'] and audit['residual']<1e-7 and audit['spectral_radius']<1 and audit['stability_residual']<min(1e-5,1-audit['spectral_radius']) and audit['sensitivity_residual']<1e-5
original_build=tracer_reference.build

def build(ocean,carry,**kwargs):
 result=original_build(ocean,carry,**kwargs)
 current=result['metadata'];dataset=Path(current['dataset'])
 with np.load(dataset) as data:
  same=set(data.files)==set(old_data) and all(np.array_equal(data[k],old_data[k]) for k in data.files)
 settings_same=current['native_fine_settings']==metadata['native_fine_settings']
 report['frozen_reference_eligibility']=dict(exact_dataset_arrays=same,same_refined_settings=settings_same,current_dataset=reference(dataset),old_dataset=reference(old_dataset),frozen_phase_population=prior['target_snapshot'],historical_branch_certificate=audit);save()
 target=result['response_target']
 def response_target(kind,*,steps,heldout,statistics=None):
  if kind!='statistics' or not (same and settings_same):return target(kind,steps=steps,heldout=heldout,statistics=statistics)
  assert heldout and statistics is not None
  period=round(360*86400/ocean.dt)
  count=period//math.gcd(period,statistics['sample_stride'])
  if count!=len(phases):return target(kind,steps=steps,heldout=heldout,statistics=statistics)
  samples=jnp.asarray(phases);mean=jnp.mean(samples,axis=0)
  values=jnp.stack((mean,jnp.mean((samples-mean)**2,axis=0),jnp.mean(jax.nn.sigmoid(samples-statistics['thresholds']),axis=0)))
  reuse=dict(parent_report=reference(parent),target_snapshot=prior['target_snapshot'],phase_samples=count,same_sampling_population=True,thresholds=np.asarray(statistics['thresholds']).tolist(),branch_certificate=audit,scope='Frozen independently refined Veros periodic orbit on its archived validated source. Compute statistics of the exact same twelve-phase population; no new refined integration, estimator derivative, or forward ensemble is claimed.')
  report['frozen_reference_reuses'].append(reuse);current['frozen_periodic_statistics']=reuse;save()
  return values
 result['response_target']=response_target
 return result
tracer_reference.build=build
original_solve=ImplicitResponse.solve

def persist(engine,result):
 key=hashlib.sha256(result['inputs'].tobytes()).hexdigest();name=root/('root-'+key+'.npz')
 if not name.exists():np.savez_compressed(name,**{k:result[k] for k in ('state','inputs','initial_state','observations')})
 prepared=engine.mapping.__self__.prepared
 law=prepared._tracer_closure
 report['root_snapshots'][key]=dict(**reference(name),context=dict(tracer_closure=None if law is None else law.__module__+'.'+law.__qualname__,period_steps=engine.mapping.__self__.period_steps,state_dimension=result['state'].size),metadata={k:v for k,v in result.items() if k not in ('state','inputs','initial_state','observations')})
def solve(self,inputs):
 if self not in engines:engines.append(self)
 result=original_solve(self,inputs)
 if result['converged']:persist(self,result)
 save();return result
ImplicitResponse.solve=solve
original_forward=Response.forward_statistics

def forward(self,z,*,seed=0,doubled=False,realized=False):
 values=np.asarray(original_forward(self,z,seed=seed,doubled=doubled,realized=realized))
 report['forward_evaluations'].append(dict(full_controls=np.asarray(self.full(z)).tolist(),seed=seed,doubled=doubled,realized=realized,thresholds=np.asarray(self.thresholds).tolist(),window_steps=self.window_steps,burnin_steps=self.burnin_steps,n_windows=self.windows*(2 if doubled else 1),tracer_closure=self.ocean.prepared._tracer_closure.__qualname__,statistics=values.tolist()));save();return values
Response.forward_statistics=forward
try:
 run('closure_statistics',config,checks)
 report.update(status='passed' if all(c['passed'] for c in checks.items) else 'failed',completed_case=True)
except Exception as e:report.update(status='error',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
for engine in engines:
 for result in engine.cache.values():
  if result['converged']:persist(engine,result)
report['scope']='Full closure_statistics task on the forced dissipative basin study, with original coarse independent-forward and derivative gates. Frozen refined phases qualify only after exact dataset/settings/population and historical certificate checks; otherwise generate a fresh refined statistical reference. Fitted branch checks precede transfer work.';save()
