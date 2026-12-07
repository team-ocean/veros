"""Verify the native positive-TKE diffusion equation before ocean integration."""

from pathlib import Path
import hashlib
import json
import os
import time

device=os.environ.get("VEROS_POSITIVE_TKE_DEVICE","cpu")
if device=="gpu":os.environ.update(JAX_PLATFORMS="cuda,cpu",XLA_PYTHON_CLIENT_PREALLOCATE="false")
from benchmarks.ad_demos.baseline import configure

configure(device)
import jax
import jax.numpy as jnp
import numpy as np
from veros.routines import tracing_context
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
from positive_tke_diffusion_reference import solve
from positive_tke_diffusion_native import positive_diffusion_column

root=Path(__file__).resolve().parent
output=root/("positive-tke-diffusion-native-verification-"+device+".json")
assert not output.exists()
parent=root/"positive-tke-diffusion-reference-verification.json"
proof=json.loads(parent.read_text());assert proof["status"]=="passed"
helper=root/"positive_tke_diffusion_native.py"
started=time.perf_counter()
report=dict(status="running",producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    helper=dict(path=str(helper),sha256=hashlib.sha256(helper.read_bytes()).hexdigest()),
    provenance=collect(dict(setup="forward_gradient_test",device=device),source_directory=root/("positive-tke-diffusion-native-"+device+"-sources")),
    adopted=False,ocean_steps=0,checks=[],
    scope="Native 32-column TDMA policy solve versus independent convex-verified reference, including dry "
    "bottom levels, single wet layers, signed/zero sources, positive scaling to 1e-100, JIT/JVP/VJP/FD. "
    "Serial implementation only; no physical-model or trajectory acceptance.")
write_result(output,report)
rng=np.random.default_rng(319)
columns,nz=32,15
width=rng.uniform(.2,2,size=(columns,nz))
conductance=rng.uniform(.01,3,size=(columns,nz-1))
bottom=rng.integers(0,nz,size=columns)
bottom[0]=nz-1
water=np.arange(nz)[None,:]>=bottom[:,None]
edge=np.arange(nz)[None,:]==bottom[:,None]
a=np.zeros((columns,nz));b=np.ones_like(a);c=np.zeros_like(a)
for row in range(columns):
    for k in range(bottom[row],nz-1):
        value=conductance[row,k]
        b[row,k]+=value/width[row,k];c[row,k]=-value/width[row,k]
        b[row,k+1]+=value/width[row,k+1];a[row,k+1]=-value/width[row,k+1]
rhs=rng.normal(size=a.shape)*water
rhs[1]=-abs(rhs[1]);rhs[2]=0;rhs[3]=abs(rhs[3])
rates=rng.uniform(0,2,size=a.shape)*water
drhs=rng.normal(size=a.shape)*water*.05;drhs[2]=0
expected=[];corrections=[]
for row in range(columns):
    matrix=np.diag(b[row])+np.diag(a[row,1:],-1)+np.diag(c[row,:-1],1)
    energy,q,_=solve(matrix,rates[row],rhs[row])
    expected.append(energy);corrections.append(q)
expected=np.asarray(expected);corrections=np.asarray(corrections)
args=tuple(jnp.asarray(value[:,None]) for value in (a,b,c,rhs,water,edge,b,rates))


def evaluate(values):
    with tracing_context():return positive_diffusion_column(*values)


actual,q=jax.jit(evaluate)(args)
np.testing.assert_allclose(actual[:,0],expected,rtol=1e-12,atol=1e-12)
np.testing.assert_allclose(q[:,0],corrections,rtol=1e-12,atol=1e-12)
report["checks"].append(dict(name="native independent reference",passed=True,error_max=float(np.max(abs(np.asarray(actual[:,0])-expected)))))
for scale in (1e-10,1e-100):
    scaled=list(args);scaled[3]=scaled[3]*scale
    energy,correction=evaluate(tuple(scaled))
    np.testing.assert_allclose(np.asarray(energy[:,0])/scale,expected,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(np.asarray(correction[:,0])/scale,corrections,rtol=1e-12,atol=1e-12)
report["checks"].append(dict(name="positive homogeneity through 1e-100",passed=True))


def function(z):
    values=list(args)
    multiplier=jnp.exp(z[1])
    values[0]=values[0]*multiplier
    values[1]=1+(values[1]-1)*multiplier
    values[2]=values[2]*multiplier
    values[6]=1+(values[6]-1)*multiplier
    values[3]=values[3]+z[0]*jnp.asarray(drhs[:,None])
    values[7]=values[7]*jnp.exp(z[2])
    energy,correction=evaluate(tuple(values))
    return jnp.concatenate((energy.ravel(),correction.ravel()))


point=jnp.zeros(3);direction=jnp.asarray([.2,-.3,.1])
product=jax.jvp(function,(point,),(direction,))[1]
seed=jnp.asarray(rng.normal(size=product.shape))
transpose=jax.vjp(function,point)[1](seed)[0]
np.testing.assert_allclose(jnp.vdot(seed,product),jnp.vdot(transpose,direction),rtol=1e-11,atol=1e-13)
errors=[]
for epsilon in (1e-5,1e-6):
    fd=(function(point+epsilon*direction)-function(point-epsilon*direction))/(2*epsilon)
    error=float(jnp.linalg.norm(fd-product)/jnp.linalg.norm(product));errors.append(error)
    assert error<1e-6,error
report["checks"].append(dict(name="native JVP/VJP/finite differences",passed=True,relative_errors=errors))
report.update(status="passed",seconds=time.perf_counter()-started,devices=[str(value) for value in jax.devices()])
write_result(output,report)
print(json.dumps(dict(status=report["status"],checks=report["checks"],seconds=report["seconds"])))
