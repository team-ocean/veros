"""Verify corrected finite closure cases and independently reconstruct column bounds."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from scipy.optimize import nnls
from benchmarks.ad_demos.triage import verify_aligned_finite_closure
from benchmarks.ad_demos.__main__ import write_result

root = Path(__file__).parent
output = root/'aligned-finite-closure-refined-audit.json'
assert not output.exists()
started = time.perf_counter()
report = dict(status='running', cases=[], new_ocean_operator_calls=0,
              producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
for kind in ('local','trajectory'):
    current = root/(f'closure-{kind}-aligned-refined/result.json' if kind == 'trajectory' else f'closure-{kind}-aligned/result.json')
    original = root.parent/f'optimization-m2/analytic-reference-verification/closure_{kind}.json'
    validation = verify_aligned_finite_closure(root.parent,current.resolve(),original.resolve())
    assert validation['valid'],validation
    case = json.loads(current.read_text())
    ref = case['metrics']['refined_reference']
    with np.load(ref['dataset']) as data:
        t = data['train_tracers']
        raw = data['train_vertical_correction']
        target = raw[:,:,2:-2,2:-2]
        volume = data['coarse_volume']
        scales = data['training_normalization']
        # Positive face conductance absorbs metric factors. Its dual cone is
        # invariant under positive column scaling, permitting volume form here.
        primal,dual,max_polar_violation = 0.,0.,0.
        for n in range(t.shape[0]):
            for i,j in np.ndindex(volume.shape[:2]):
                wet = volume[i,j]>0
                faces = np.flatnonzero(wet[:-1]&wet[1:])
                a = np.zeros((2*volume.shape[-1],faces.size))
                for c,k in enumerate(faces):
                    gradient=(t[n,:,i,j,k+1]-t[n,:,i,j,k])/scales
                    for tracer in range(2):
                        a[tracer*volume.shape[-1]+k,c]=gradient[tracer]/volume[i,j,k]
                        a[tracer*volume.shape[-1]+k+1,c]=-gradient[tracer]/volume[i,j,k+1]
                norm=np.linalg.norm(a,axis=0)
                a=a[:,norm>0]/norm[norm>0]
                b=(target[n,:,i,j]/scales[:,None]).reshape(-1)
                x,error=nnls(a,b) if a.shape[1] else (np.zeros(0),np.linalg.norm(b))
                polar=b-a@x
                for _ in range(8):
                    violation=a.T@polar
                    if np.all(violation<=0):break
                    correction=np.linalg.lstsq(a.T,np.maximum(violation,0)+256*np.finfo(float).eps*(abs(a).T@abs(polar)),rcond=None)[0]
                    polar-=correction
                assert np.all(a.T@polar<=0)
                max_polar_violation=max(max_polar_violation,float(np.max(a.T@polar,initial=0.)))
                primal+=error**2
                dual+=max(0.,2*b@polar-polar@polar)
        primal/=raw.size;dual/=raw.size
    np.testing.assert_allclose(dual,ref['positive_flux_loss_lower_bound'],rtol=2e-11,atol=1e-12)
    np.testing.assert_allclose(primal,dual,rtol=2e-11,atol=1e-12)
    threshold=.1*case['metrics']['closure_representability']['initial_training_loss']
    report['cases'].append(dict(case=case['demo'],validation=validation,
                               checks=len(case['checks']),failed_checks=[c for c in case['checks'] if not c['passed']],
                               aligned_reference_relative_error=validation['geometry']['relative_error'],
                               column_primal_loss=primal,column_dual_lower_bound=dual,
                               max_dual_violation=max_polar_violation,training_threshold=threshold,
                               training_target_excluded=dual>=threshold))
assert report['cases'][0]['training_target_excluded']
report.update(status='passed',seconds=time.perf_counter()-started,
              scope='Original finite scientific programs on corrected same-domain references; independent saved-face and source checks; independently reconstructed primal/dual column diffusion bounds. Scientific failures are retained, not acceptance passes.')
write_result(output,report)
print(dict(status=report['status'],cases=[dict(case=c['case'],checks=c['checks'],failed=len(c['failed_checks']),bound=c['column_dual_lower_bound']) for c in report['cases']],seconds=report['seconds']))
