"""Bind the bound and stopped case to immutable final reports and original checks."""
from pathlib import Path
import hashlib,json,time
import numpy as np
root=Path(__file__).parent;destination=root/'statistics-information-bound-verification.json';assert not destination.exists();start=time.perf_counter()
def read(name):
 p=root/name;return json.loads(p.read_text()),dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
case,case_ref=read('statistics-observation/result.json');bound,bound_ref=read('statistics-information-bound.json');excluded,excluded_ref=read('statistics-observation-exclusion.json')
assert bound['status']=='measured' and all(c['passed'] for c in bound['checks'])
assert case['demo']=='observation_statistics' and case['config']['setup']=='adjusted_basin'
assert excluded['parent_report']['sha256']==case_ref['sha256'] and excluded['bound_report']['sha256']==bound_ref['sha256']
assert Path(excluded['parent_report']['path']).resolve()==Path(case_ref['path']).resolve()
assert Path(excluded['bound_report']['path']).resolve()==Path(bound_ref['path']).resolve()
required=bound['root_reuse']['required_source_hashes']
assert all(case['provenance']['source_sha256'][k]==v for k,v in required.items())
old_gradient=np.asarray(next(c['detail'] for c in case['checks'] if c['name']=='finite statistical gradient'))
audit=next(c for c in bound['checks'] if c['name']=='source-matched existing target gradient')['detail']
assert np.array_equal(old_gradient,np.asarray(audit['expected']))
matrix=np.asarray(bound['metrics']['full_moment_jacobian']);rows=np.asarray(bound['metrics']['candidate_rows'])
assert np.array_equal(rows,np.concatenate([np.arange(16)+20*i for i in range(3)]))
gradient=matrix[19];np.testing.assert_allclose(gradient,old_gradient,rtol=1e-5,atol=1e-8)
precision=np.eye(5)+matrix[rows].T@matrix[rows];covariance=np.linalg.inv(precision)
residual=float(np.linalg.norm(precision@covariance-np.eye(5),ord=np.inf));assert residual<1e-10 and np.linalg.eigvalsh(covariance).min()>0
prior_variance=float(gradient@gradient);variance=float(gradient@covariance@gradient)
criterion=next(c for c in case['checks'] if c['name']=='future-transport variance reduced by 20%');assert not criterion['passed']
np.testing.assert_allclose(prior_variance,criterion['detail'][0],rtol=1e-5,atol=1e-10)
assert variance<=criterion['detail'][-1]+1e-10 and variance>.8*prior_variance+1e-10
record=dict(status='passed',seconds=time.perf_counter()-start,parent_reports=[case_ref,bound_ref,excluded_ref],gradient_same_as_final_case=True,required_model_source_sha256=required,covariance_inverse_residual=residual,prior_variance=prior_variance,all_candidate_variance=variance,maximum_variance_reduction=1-variance/prior_variance,original_target_excluded=True,scope='Final immutable case and bound reports. Recompute the Gaussian information relaxation and bind the target gradient to the final stopped case. The bound report itself captured an earlier running-case hash; its retained gradient values match the final case exactly. No completion of the stopped nonlinear ensemble is claimed.')
destination.write_text(json.dumps(record,indent=2)+'\n')
verified=dict(excluded,status='investigated_scientific_exclusion',verification_report=dict(path=str(destination),sha256=hashlib.sha256(destination.read_bytes()).hexdigest()),exclusion_parent=excluded_ref)
path=root/'statistics-observation-exclusion-verified.json';assert not path.exists();path.write_text(json.dumps(verified,indent=2)+'\n');print(json.dumps({k:record[k] for k in ('status','seconds','maximum_variance_reduction','original_target_excluded')}))
