"""Verify the proposed signed-energy column against independent convex solves."""

from pathlib import Path
import hashlib
import json
import time
import numpy as np
from scipy.optimize import nnls
from positive_tke_diffusion_reference import solve,tangent

root=Path(__file__).resolve().parent
output=root/"positive-tke-diffusion-reference-verification.json"
assert not output.exists()
started=time.perf_counter()
rng=np.random.default_rng(304)


def matrix(width,conductance,dwidth=None,dconductance=None):
    n=len(width); result=np.eye(n) if dwidth is None else np.zeros((n,n))
    for k,c in enumerate(conductance):
        for row,neighbor in ((k,k+1),(k+1,k)):
            value=c/width[row] if dwidth is None else dconductance[k]/width[row]-c*dwidth[row]/width[row]**2
            result[row,row]+=value;result[row,neighbor]-=value
    return result


errors=[];derivative_errors=[];budget_errors=[];iterations=[];max_kkt=0.
for sample in range(64):
    n=int(rng.integers(2,16))
    width=rng.uniform(.2,2,n)
    conductance=rng.uniform(.01,3,n-1)
    rates=rng.uniform(0,2,n)
    rhs=rng.normal(size=n)
    if sample==0:rhs[:]=0
    if sample==1:rhs=-abs(rhs)
    if sample==2:rhs=abs(rhs)
    diffusion=matrix(width,conductance)
    energy,correction,info=solve(diffusion,rates,rhs)
    positive=info["positive"]
    symmetric=width[:,None]*(diffusion+np.diag(rates))
    np.testing.assert_allclose(symmetric,symmetric.T,rtol=1e-14,atol=1e-14)
    cholesky=np.linalg.cholesky(symmetric).T
    target=np.linalg.solve(cholesky.T,width*rhs)
    oracle,_=nnls(cholesky,target,maxiter=100*n)
    errors.append(float(np.max(abs(oracle-positive))))
    np.testing.assert_allclose(positive,oracle,rtol=1e-10,atol=1e-11)
    assert np.min(positive)>=-1e-13
    np.testing.assert_allclose(np.maximum(energy,0),positive,rtol=1e-11,atol=1e-12)
    residual=energy+(diffusion-np.eye(n)+np.diag(rates))@positive-rhs
    expected=np.zeros(n);expected[-1]=correction
    np.testing.assert_allclose(residual,expected,rtol=1e-11,atol=1e-12)
    budget=float(width@(energy-rhs)+width@(rates*positive)-width[-1]*correction)
    budget_errors.append(abs(budget));assert abs(budget)<1e-11
    gradient=(diffusion+np.diag(rates))@positive-rhs
    violation=max(float(np.max(abs(positive*gradient))),float(max(0,-np.min(gradient))))
    max_kkt=max(max_kkt,violation);assert violation<1e-11
    iterations.append(info["iterations"]);assert info["iterations"]<=n+1
    assert correction>=0 and energy[-1]>=0 and np.all(rates*positive>=-1e-13)
    if sample<2:
        np.testing.assert_array_equal(positive,np.zeros(n))
        continue
    dw=rng.normal(size=n)*.03;dc=rng.normal(size=n-1)*.02;dr=rng.normal(size=n)*.01;df=rng.normal(size=n)*.1
    ddiffusion=matrix(width,conductance,dw,dc)
    _,_,derivative,dcorrection,_=tangent(diffusion,rates,rhs,ddiffusion,dr,df)
    for epsilon in (1e-5,1e-6):
        plus=solve(matrix(width+epsilon*dw,conductance+epsilon*dc),rates+epsilon*dr,rhs+epsilon*df)
        minus=solve(matrix(width-epsilon*dw,conductance-epsilon*dc),rates-epsilon*dr,rhs-epsilon*df)
        assert np.array_equal(plus[2]["active"],info["active"]) and np.array_equal(minus[2]["active"],info["active"])
        assert plus[2]["surface_active"]==minus[2]["surface_active"]==info["surface_active"]
        fd=(plus[0]-minus[0])/(2*epsilon)
        error=float(np.linalg.norm(fd-derivative)/max(np.linalg.norm(derivative),1e-30))
        derivative_errors.append(error);assert error<1e-6,error
        np.testing.assert_allclose((plus[1]-minus[1])/(2*epsilon),dcorrection,rtol=1e-6,atol=1e-9)
helper=root/"positive_tke_diffusion_reference.py"
report=dict(status="passed",producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    helper=dict(path=str(helper),sha256=hashlib.sha256(helper.read_bytes()).hexdigest()),columns=64,
    maximum_oracle_difference=max(errors),maximum_tangent_relative_error=max(derivative_errors),
    maximum_budget_residual=max(budget_errors),maximum_kkt_violation=max_kkt,maximum_policy_iterations=max(iterations),
    adopted=False,ocean_steps=0,seconds=time.perf_counter()-started,
    scope="Independent NumPy reference for diffusing only positive updated TKE, keeping negative stored values "
    "local. A nonnegative least-squares oracle minimizes the equivalent strictly convex volume-weighted "
    "quadratic. Check complementarity, conservation, nonnegative dissipation and derivatives of actual "
    "equations away from policy switches. This changes the forward model and is not ocean acceptance.")
output.write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
