"""Bind the primitive correction to native regressions and scoped global products."""
from pathlib import Path
import ast
import hashlib
import json
import numpy as np
from benchmarks.ad_demos.__main__ import write_result

root=Path(__file__).parent
output=root/'remap-coincident-completion.json'
assert not output.exists()
def reference(path):
    return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def read(name):
    p=root/(name+'.json');return json.loads(p.read_text()),reference(p)

before,before_ref=read('remap-coincident-roundoff-probe')
after,after_ref=read('remap-coincident-primitive-probe')
assert len(before['rows'])==len(after['rows'])==6
for old,new in zip(before['rows'],after['rows']):
    assert (old['levels'],old['kind'])==(new['levels'],new['kind'])
    for field in ('widths','direction','expected'):np.testing.assert_array_equal(old[field],new[field])
    assert old['analytic_max_error']>0.1 and new['analytic_max_error']<2e-13
    assert max(sample['max_error']for sample in new['samples'])<2e-7
verification=[]
for name,count in (('remap-coincident-primitive-verification',11),('remap-geometry-regression-verification',35)):
    report,ref=read(name)
    assert report['status']=='passed' and report['pytest_exit_code']==0
    calls=[p for p in report['phases']if p['when']=='call']
    assert len(report['collected'])==len(calls)==count and all(c['outcome']=='passed'for c in calls)
    assert report['provenance']['source_sha256']['veros/remapping.py']==reference(Path('veros/remapping.py'))['sha256']
    verification.append(dict(evidence=ref,tests=count))
legacy,legacy_ref=read('research-global-channel-production-products')
default,default_ref=read('research-global-channel-remap-corrected-products')
policy,policy_ref=read('research-global-channel-nonstable-products')
assert default['status']=='failed' and default['phase']=='complete'
assert [c['detail']for c in default['checks']if c['name'] in ('two scalar finite differences amoc','two scalar finite differences acc')]==[3,3]
assert not next(c['passed']for c in default['checks']if c['name']=='two scalar finite differences heat')
assert policy['status'] in ('passed','failed') and policy['phase']=='complete'
policy_passed=policy['status']=='passed'
if policy_passed:
    assert len(policy['checks'])==8 and all(c['passed']for c in policy['checks'])
    assert all(s['checkpoint_observation_discrepancy']<=1e-10 for s in policy['checkpoint_statistics'])
    assert policy['cache_releases']>=2
primal_before=np.asarray(legacy['observations']);primal_after=np.asarray(default['observations'])
result=dict(status='passed',producer=reference(Path(__file__)),source=reference(Path('veros/remapping.py')),
    counterexample=dict(before=before_ref,after=after_ref,maximum_prior_analytic_error=max(r['analytic_max_error']for r in before['rows']),
                        maximum_corrected_analytic_error=max(r['analytic_max_error']for r in after['rows'])),
    verification=verification,global_default=dict(before=legacy_ref,after=default_ref,derivatives_verified=False,
        amoc_acc_matches=3,heat_matches=0,transpose_skipped=True,
        primal_relative_difference=float(np.linalg.norm(primal_after-primal_before)/max(np.linalg.norm(primal_before),1.))),
    global_nonstable=dict(evidence=policy_ref,derivatives_verified=policy_passed,checks=policy['checks'],
                         forward_policy_comparison=policy['default_primal_comparison']),
    matrix_cases_cleared=0,ten_year_derivative_verified=False,
    scope='Cumulative remap reconstruction and its shape derivatives with constant tracers on irregular coincident grids; 46 native/core/reference/setup tests. The one-step global default neutral policy retains heat/profile failures. The opt-in nonstable policy is separately measured; neither configuration establishes full geometry, adjusted global, or ten-year acceptance.')
write_result(output,result)
print(dict(status=result['status'],tests=sum(r['tests']for r in verification),global_nonstable_passed=policy_passed,matrix_cases_cleared=0))
