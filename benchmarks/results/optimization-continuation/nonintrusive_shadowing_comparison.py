"""Compare independent segmented tangent and adjoint shadowing on reference maps."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import time
import traceback

import numpy as np
from benchmarks.ad_demos.nonintrusive_shadowing import nilss, nilsas
from benchmarks.ad_demos.chaotic_response import expanding_density_response

root = Path(__file__).resolve().parent
directory = root / 'nonintrusive-shadowing-comparison'
assert not directory.exists()
directory.mkdir()
output = directory/'result.json'
started = time.perf_counter()
parent_path = root/'chaotic-full-response/result.json'
parent = json.loads(parent_path.read_text())
assert parent['status'] == 'passed' and all(row['passed'] for row in parent['checks'])
for name in ('benchmarks/ad_demos/chaotic_response.py', 'benchmarks/ad_demos/feasibility.py'):
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == parent['source_sha256'][name]
report = dict(status='running', producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parents=[dict(path=str(parent_path),sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest())], source_sha256={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in ('benchmarks/ad_demos/nonintrusive_shadowing.py','test/nonintrusive_shadowing_test.py')}, versions={name:importlib.metadata.version(name) for name in ('numpy','scipy')}, samples=[], checks=[], ocean_steps=0, completed_ocean_case=False, references=['https://arxiv.org/html/1611.00880v5','https://arxiv.org/html/1801.08674#A2'], scope='Research NILSS/NILSAS comparison for discrete maps without neutral directions. A conjugated invertible cat map has a known nonzero full response and one unstable mode out of two state directions. A separate noninvertible expanding-map stress test reuses validated density and forward-ensemble evidence to expose missing unstable response. No ocean estimator, neutral-mode treatment or ocean stationarity is established.')

def save():
    report['seconds'] = time.perf_counter()-started
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(report,indent=2)+'\n')
    temporary.replace(output)

def check(name, passed, **detail):
    report['checks'].append(dict(name=name,passed=bool(passed),detail=detail))
    save()
    assert passed, (name,detail)

def compare(identity, matrix, forcing, gradient, basis, length, segment, exact):
    begin = time.perf_counter()
    tangent = nilss(lambda step,vectors:matrix@vectors,forcing,basis,segment)
    adjoint = nilsas(lambda step,vectors:matrix.T@vectors,gradient,basis,segment)
    forward = np.einsum('tdo,tdp->op',gradient,tangent['values'][:-1])/length
    backward = np.einsum('tdo,tdp->op',adjoint['values'][1:],forcing)/length
    boundary = (adjoint['values'][0].T@tangent['values'][0]-adjoint['values'][-1].T@tangent['values'][-1])/length
    arrays = directory/(identity+'.npz')
    np.savez_compressed(arrays,forcing=forcing,observable_gradient=gradient,tangent=tangent['values'],adjoint=adjoint['values'])
    row = dict(identity=identity,length=length,segment_length=segment,tangent_response=forward.tolist(),adjoint_response=backward.tolist(),boundary_term=boundary.tolist(),seconds=time.perf_counter()-begin,arrays=dict(path=str(arrays),sha256=hashlib.sha256(arrays.read_bytes()).hexdigest()))
    for label,result in (('nilss',tangent),('nilsas',adjoint)):
        row[label] = {name:value.tolist() if isinstance(value,np.ndarray) else value for name,value in result.items() if name != 'values'}
    report['samples'].append(row)
    check('native forward/backward equations',max(tangent['recurrence_residual'],adjoint['recurrence_residual']) < 1e-9,identity=identity)
    check('independent finite-window boundary identity',np.allclose(forward-backward,boundary,atol=1e-10,rtol=1e-10),identity=identity)
    check('changed segment numerical solve',max(tangent['reduced_system_residual'],adjoint['reduced_system_residual']) < 1e-7,identity=identity)
    if exact is not None:
        check('known conjugacy response',max(np.max(abs(forward-exact)),np.max(abs(backward-exact))) < 0.05,identity=identity,exact=exact.tolist())
        check('one unstable mode in two-dimensional map',tangent['homogeneous_modes']==adjoint['homogeneous_modes']==1 and tangent['state_dimension']==2,identity=identity)
    return forward,backward

save()
try:
    matrix = np.array([[2.,1.],[1.,1.]])
    eigenvalues,vectors = np.linalg.eigh(matrix)
    basis = vectors[:,1:]
    for seed in (12,37):
        for length in (2048,8192):
            orbit = np.zeros((length+1,2))
            orbit[0] = np.random.default_rng(seed).uniform(size=2)
            for step in range(length):
                orbit[step+1] = (matrix@orbit[step])%1
            q = np.zeros((length+1,2,2))
            q[:,0,0] = np.sin(2*np.pi*orbit[:,0])/(2*np.pi)
            q[:,1,1] = np.sin(2*np.pi*orbit[:,1])/(2*np.pi)
            forcing = q[1:]-matrix@q[:-1]
            gradient = np.zeros((length,2,2))
            gradient[:,0,0] = -2*np.pi*np.sin(2*np.pi*orbit[:-1,0])
            gradient[:,1,1] = -2*np.pi*np.sin(2*np.pi*orbit[:-1,1])
            previous = None
            for segment in (4,8):
                result = compare(f'cat-seed{seed}-n{length}-s{segment}',matrix,forcing,gradient,basis,length,segment,-0.5*np.eye(2))
                if previous is not None:
                    check('segment-length independence',max(np.max(abs(a-b)) for a,b in zip(result,previous)) < 1e-8,seed=seed,length=length)
                previous = result
    # Invariant samples are independent of the trajectory and shadowing solves.
    # h_s(x)=x+s*sin(2*pi*x)/(2*pi) pushes uniform cat-map measure forward.
    samples = np.random.default_rng(119).uniform(size=(64,2048,2))
    for epsilon in (0.03,0.01):
        shift = np.sin(2*np.pi*samples)/(2*np.pi)
        difference = (np.cos(2*np.pi*(samples+epsilon*shift))-np.cos(2*np.pi*(samples-epsilon*shift)))/(2*epsilon)
        estimates = difference.mean(axis=1)
        mean,error = estimates.mean(axis=0),estimates.std(axis=0,ddof=1)/8
        check('independent invariant forward samples',np.all(abs(mean+0.5)<=3*error+1e-4),epsilon=epsilon,mean=mean.tolist(),standard_error=error.tolist(),scope='Known invariant pushforward samples, not an ocean forward ensemble')
    exact = expanding_density_response()['gradient']
    for seed in (12,37):
        length = 8192
        bits = np.random.default_rng(seed).integers(0,2,size=length+54)
        orbit = np.convolve(bits,2.**-np.arange(53,0,-1),mode='valid')[:length+1]
        harmonics = np.array([1,2,4])
        forcing = (np.sin(2*np.pi*orbit[:-1,None]*harmonics)/(2*np.pi))[:,None,:]
        gradient = (-2*np.pi*harmonics*np.sin(2*np.pi*orbit[:-1,None]*harmonics))[:,None,:]
        forward,backward = compare(f'expanding-seed{seed}',np.array([[2.]]),forcing,gradient,np.ones((1,1)),length,8,None)
        check('both shadowing candidates omit nonzero invariant response',max(abs(forward[0,1]),abs(backward[0,1])) < 0.08 and min(abs(forward[0,1]-exact[0,1]),abs(backward[0,1]-exact[0,1])) > 0.4,seed=seed,full=float(exact[0,1]),scope='Noninvertible stress test; no diffeomorphism theorem assumed')
    report.update(status='passed',decision='Neither bare shadowing candidate is accepted as a full-response ocean estimator. Reduced tangent and independent backward-adjoint prototypes pass the reference-map gates; the separate expanding-map bias remains. Ocean stationary sampling and a validated missing-response contribution remain prerequisites.')
    save()
except Exception:
    report.update(status='error',error=traceback.format_exc())
    save()
    raise
