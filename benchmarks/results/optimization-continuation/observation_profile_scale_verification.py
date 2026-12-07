"""Audit archived profile differences without repeating a model evaluation."""
from pathlib import Path
import hashlib
import json
import time
import zipfile

import numpy as np
root=Path(__file__).resolve().parent
output=root/'observation-profile-scale-verification.json'
assert not output.exists()
paths=[root/'observation-trajectory-finite-update-scales/result.json',root/'observation-trajectory-finite-update-smaller-scales/result.json']
coarse,fine=[json.loads(path.read_text()) for path in paths]
started=time.perf_counter()
assert coarse['status']==fine['status']=='measured'
parent_ref=fine['parent'];parent_path=Path(parent_ref['path'])
assert hashlib.sha256(parent_path.read_bytes()).hexdigest()==parent_ref['sha256']==coarse['parent']['sha256']
parent=json.loads(parent_path.read_text())
original=next(row for row in parent['checks'] if row['name']=='finite T/S observation prediction')
assert not original['passed'] and fine['original_failed_check']==original
assert fine['original_update_replay_maximum_error']==coarse['original_update_replay_maximum_error']==0
for report in (coarse,fine):
    for ref in (report['producer'],report['original_source_archive']):
        assert hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()==ref['sha256']
    assert report['new_adjoint_evaluations']==0 and not report['completed_case']
    with zipfile.ZipFile(report['original_source_archive']['path']) as archive:
        for name,digest in report['frozen_sources_verified'].items():
            assert hashlib.sha256(archive.read(name)).hexdigest()==digest
            assert hashlib.sha256((Path(report['provenance']['frozen_package_root'])/name).read_bytes()).hexdigest()==digest
    assert report['provenance']['versions']==parent['provenance']['versions']
assert fine['prior_samples']==coarse['samples']
assert fine['previous_scale_audit']['sha256']==hashlib.sha256(paths[0].read_bytes()).hexdigest()
expected=np.asarray(original['detail']['expected']).reshape(12,15)/1e-3
rows=[]
for sample in coarse['samples']+fine['samples']:
    plus,minus,baseline=[np.asarray(sample[name]).reshape(12,15) for name in ('plus','minus','baseline')]
    assert np.isfinite([plus,minus,baseline]).all()
    epsilon=sample['epsilon']
    errors=np.sqrt(np.sum(((plus-minus)/(2*epsilon)-expected)**2,axis=1))
    norms=np.sqrt(np.sum(expected**2,axis=1))
    passed=errors<=2e-3*norms+1e-8
    assert passed.tolist()==[row['passed'] for row in sample['groups']]
    assert bool(passed.all())==sample['all_groups_match']
    assert np.allclose(errors,[row['error'] for row in sample['groups']],rtol=1e-12,atol=1e-12)
    original_tolerance=np.allclose(plus-baseline,epsilon*expected,rtol=original['detail']['rtol'],atol=original['detail']['atol'])
    assert original_tolerance==sample['original_prediction_tolerance_passed']
    rows.append(dict(epsilon=epsilon,matching_profile_groups=int(passed.sum()),all_profile_groups_match=bool(passed.all()),maximum_relative_profile_error=float(np.max(errors/norms)),finite_update_prediction_passed=bool(original_tolerance)))
matches=[row['epsilon'] for row in rows if row['all_profile_groups_match']]
assert matches==[3e-7,1e-7]
report=dict(status='passed',producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),parents=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in [*paths,parent_path]],samples=rows,matching_scales=matches,original_finite_update_check_retained=original,new_ocean_steps=0,new_adjoint_evaluations=0,completed_case=False,seconds=time.perf_counter()-started,scope='Independent saved-vector audit of all twelve profile groups across nine paired scales on the archived source. The joint seven-control direction passes the unchanged 2e-3 norm plus 1e-8 tolerance at 3e-7 and 1e-7. No claim about other Jacobian directions, current-source full acceptance, a Taylor plateau, posterior adequacy or the failed original 1e-3 update is promoted.')
output.write_text(json.dumps(report,indent=2)+'\n')
print('Nine saved scales audited; two all-profile matches, original update failure retained')
