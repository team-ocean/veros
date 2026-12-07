"""All-candidate Gaussian information bound before further selection searches."""
from pathlib import Path
import hashlib,time,json,traceback
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax.numpy as jnp,numpy as np
from veros.adjustment import ImplicitResponse
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.research import jacobian
from benchmarks.ad_demos.inverse import observation_covariance
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.__main__ import write_result
path=Path(__file__).parent/'statistics-information-bound.json';assert not path.exists();start=time.perf_counter()
config=dict(setup='adjusted_basin',physics='fixed',mode='study',steps=None,spinup_steps=0,neutral_policy='nonstable',ram_checkpoints=64,disk_checkpoints=0)
report=dict(status='running',config=config,provenance=collect(config,source_directory=path.parent/'sources'),probe_source_snapshot=__file__,probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());checks=Checks()
def save():report.update(seconds=time.perf_counter()-start,checks=checks.items,metrics=checks.metrics);write_result(path,report)
checks.on_update=save;save()
parent=path.parent/'statistics-sensitivity/result.json';prior=json.loads(parent.read_text());assert prior['status']=='passed'
required=[k for k in prior['provenance']['source_sha256'] if k.startswith('veros/') or k in ('benchmarks/ad_demos/research_ocean.py','benchmarks/ad_demos/adjusted_basin.py','benchmarks/ad_demos/responses.py')]
assert all(prior['provenance']['source_sha256'][k]==report['provenance']['source_sha256'][k] for k in required)
ref=next(iter(prior['root_snapshots'].values()));snapshot=Path(ref['path']);assert hashlib.sha256(snapshot.read_bytes()).hexdigest()==ref['sha256']
with np.load(snapshot) as data:old={k:data[k] for k in data.files}
report['parent_report']=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),root_snapshot=ref)
solve_original=ImplicitResponse.solve
reused=[False]
def solve(self,inputs):
 inputs=np.asarray(inputs);key=hashlib.sha256(inputs.tobytes()).digest()
 if key not in self.cache and np.array_equal(inputs,old['inputs']) and np.array_equal(np.asarray(self.initial(inputs)),old['initial_state']):
  residual=self.norm(old['state']-np.asarray(self.mapping(old['state'],inputs)));raw=np.asarray(self.observe(old['state'],inputs))
  assert residual<self.tolerance*.1 and np.allclose(raw,old['observations'],rtol=1e-11,atol=1e-11)
  # Physical model, coordinate/response code, inputs and initial coordinates are identical.
  # The parent diagnostic certifies this same operator; no new eigensolve is needed.
  self.cache[key]=dict(ref['metadata'],**old,residual=residual);reused[0]=True
  report['root_reuse']=dict(current_residual=residual,required_source_hashes={k:report['provenance']['source_sha256'][k] for k in required},same_inputs=True,same_initial_coordinates=True,diagnostics_parent=str(parent));save()
 return solve_original(self,inputs)
ImplicitResponse.solve=solve
try:
 ocean=ResearchOcean(config,CASES['observation_statistics']);response=Response(ocean,(2,4,6,8,9),config)
 response.thresholds=jnp.asarray(prior['metrics']['climate_event_thresholds'])
 matrix=jacobian(response.function(lambda values,z:values),jnp.zeros(5))
 assert reused[0]
 rows=np.concatenate([np.arange(16)+20*i for i in range(3)])
 candidates=matrix[rows];gradient=matrix[ocean.amoc_index]
 covariance,_=observation_covariance(candidates,list(range(len(rows))),errors=np.eye(len(rows)),costs=np.ones(len(rows)))
 prior_variance=float(gradient@gradient);variance=float(gradient@covariance@gradient)
 residual=float(np.linalg.norm((np.eye(5)+candidates.T@candidates)@covariance-np.eye(5),ord=np.inf))
 parent_case=path.parent/'statistics-observation/result.json';observed=json.loads(parent_case.read_text());parent_gradient=next(c['detail'] for c in observed['checks'] if c['name']=='finite statistical gradient')
 checks.close('source-matched existing target gradient',gradient,parent_gradient,rtol=1e-5,atol=1e-8)
 checks.require('resolved covariance inverse',residual<1e-10,residual)
 checks.require('positive prior and covariance',prior_variance>1e-10 and np.linalg.eigvalsh(covariance).min()>0,prior_variance)
 target_excluded=variance>.8*prior_variance+1e-10
 checks.metrics.update(prior_variance=prior_variance,all_candidate_variance=variance,maximum_variance_reduction=1-variance/prior_variance,original_required_reduction=.2,target_excluded=bool(target_excluded),candidate_rows=rows.tolist(),full_moment_jacobian=matrix.tolist(),posterior_covariance=covariance.tolist(),covariance_inverse_residual=residual,case_parent=dict(path=str(parent_case),sha256=hashlib.sha256(parent_case.read_bytes()).hexdigest()))
 report['status']='measured' if all(c['passed'] for c in checks.items) else 'failed'
except Exception as e:report.update(status='error',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
report['scope']='All 48 candidate T/S mean, variance and smooth-event observations, with the original independent unit errors and local Gaussian prior. Removing the 12-observation selection budget provides a lower variance bound. No nonlinear posterior or global ocean claim.';save()
