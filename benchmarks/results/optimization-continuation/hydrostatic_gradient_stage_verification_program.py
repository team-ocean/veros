"""Independent native gradient, high-precision, geometry and transpose checks."""

from pathlib import Path
from decimal import Decimal, localcontext
import hashlib
import json
import os
import time

device = os.environ.get("VEROS_HYDRO_DEVICE", "cpu")
if device == "gpu":
    os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false")
from benchmarks.ad_demos.baseline import configure

configure(device)
import jax
import jax.numpy as jnp
import numpy as np
from veros.core.external.hydrostatic_gradient import hydrostatic_gradient
from veros.routines import tracing_context
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect

root = Path(__file__).resolve().parent
output = root / ("hydrostatic-gradient-stage-verification-"+device+".json")
assert not output.exists()
started = time.perf_counter()
helper = Path('/home/dion/codes/veros/benchmarks/results/optimization-continuation/hydrostatic-gradient-stage/physics/veros/core/external/hydrostatic_gradient.py')
report = dict(status="running", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
              helper=dict(path=str(helper), sha256=hashlib.sha256(helper.read_bytes()).hexdigest()),
              provenance=collect(dict(setup="forward_gradient_test", device=device), source_directory=root/("hydrostatic-gradient-stage-verification-"+device+"-sources")),
              checks=[], ocean_steps=0, adopted=False,
              scope="Native JIT full-cell wet-face gradients against independent 80-digit pressure columns, "
              "including islands, closed/cyclic boundaries, uniform profiles, density JVP/VJP and continuous "
              "metric JVP/VJP/FD. This does not establish trajectory acceptance or partial-cell dynamics.")
write_result(output, report)


def decimal_reference(rho, dzw, mu, mv, cost, dxu, dyu):
    with localcontext() as context:
        context.prec = 80
        D = lambda x: Decimal.from_float(float(x))
        p = np.empty(rho.shape, dtype=object)
        for i, j in np.ndindex(rho.shape[:2]):
            p[i,j,-1] = D(.5)*D(rho[i,j,-1])*D(9.81)/D(1024)*D(dzw[-1])
            for k in range(rho.shape[-1]-2,-1,-1):
                p[i,j,k] = p[i,j,k+1]+D(.5)*D(dzw[k])*D(9.81)/D(1024)*(D(rho[i,j,k+1])+D(rho[i,j,k]))
        east, north = np.zeros((rho.shape[0]-4,rho.shape[1]-4,rho.shape[2])), np.zeros((rho.shape[0]-4,rho.shape[1]-4,rho.shape[2]))
        for i,j,k in np.ndindex(east.shape):
            if mu[i+2,j+2,k]: east[i,j,k] = float(-(p[i+3,j+2,k]-p[i+2,j+2,k])/(D(cost[j+2])*D(dxu[i+2])))
            if mv[i+2,j+2,k]: north[i,j,k] = float(-(p[i+2,j+3,k]-p[i+2,j+2,k])/D(dyu[j+2]))
        return east,north


def evaluate(args):
    with tracing_context():
        values = hydrostatic_gradient(*args, jnp.asarray(9.81), jnp.asarray(1024.))
        return jnp.concatenate([value.ravel() for value in values])


rng = np.random.default_rng(276)
nx, ny, nz = 8, 7, 8
oracle_errors = []
for cyclic in (False, True):
    bottom = rng.integers(-1, nz, size=(nx,ny))
    wet = (bottom[...,None] >= 0) & (np.arange(nz) >= bottom[...,None])
    wet[:2] = wet[-2:] = False
    wet[:,:2] = wet[:,-2:] = False
    if cyclic:
        wet[-2:] = wet[2:4]
        wet[:2] = wet[-4:-2]
    mu, mv = np.zeros_like(wet), np.zeros_like(wet)
    mu[:-1] = wet[:-1]&wet[1:]
    mv[:,:-1] = wet[:,:-1]&wet[:,1:]
    profile = np.linspace(25.,1.,nz)
    rho = profile[None,None,:] + 1e-8*rng.normal(size=(nx,ny,nz))
    dzw = rng.uniform(50,1000,nz)
    cost,dxu,dyu = rng.uniform(.2,1.,ny),rng.uniform(1e4,5e5,nx),rng.uniform(1e4,5e5,ny)
    expected = np.concatenate([item.ravel() for item in decimal_reference(rho,dzw,mu,mv,cost,dxu,dyu)])
    args = tuple(jnp.asarray(value) for value in (rho,dzw,mu,mv,cost,dxu,dyu))
    actual = jax.jit(evaluate)(args)
    np.testing.assert_allclose(actual,expected,rtol=2e-13,atol=1e-25)
    oracle_errors.append(float(np.max(abs(np.asarray(actual)-expected))))
    uniform = list(args)
    uniform[0] = jnp.broadcast_to(jnp.asarray(profile),rho.shape)
    np.testing.assert_array_equal(evaluate(tuple(uniform)), np.zeros_like(expected))
    fixed = args

    def function(z):
        values = list(fixed)
        values[0] = values[0]+z[0]*jnp.asarray(rng_density)
        for index, scale in ((1, .2),(4,.01),(5,100.),(6,100.)):
            values[index] = values[index]+z[1]*scale*jnp.ones_like(values[index])
        return evaluate(tuple(values))

    rng_density = rng.normal(size=rho.shape)
    point = jnp.asarray([0.,0.])
    direction = jnp.asarray([.3,-.7])
    product = jax.jvp(function,(point,),(direction,))[1]
    seed = jnp.asarray(rng.normal(size=expected.shape))
    pullback = jax.vjp(function,point)[1](seed)[0]
    np.testing.assert_allclose(jnp.vdot(seed,product),jnp.vdot(pullback,direction),rtol=1e-12,atol=1e-16)
    for epsilon in (1e-3,1e-4):
        fd = (function(point+epsilon*direction)-function(point-epsilon*direction))/(2*epsilon)
        np.testing.assert_allclose(product,fd,rtol=2e-5,atol=1e-12)
    density_product = jax.jvp(evaluate,(fixed,),(tuple(jnp.asarray(rng_density) if index==0 else
                      jnp.zeros(value.shape,dtype=jax.dtypes.float0 if value.dtype==jnp.bool_ else value.dtype)
                      for index,value in enumerate(fixed)),))[1]
    density_args = list(fixed)
    density_args[0] = jnp.asarray(rng_density)
    np.testing.assert_allclose(density_product,evaluate(tuple(density_args)),rtol=1e-13,atol=1e-16)
    report["checks"].append(dict(cyclic=cyclic, passed=True, oracle_error_max=oracle_errors[-1],
                               density_linearity=True, uniform_profile_zero=True, metric_products=True))
    write_result(output, report)
report.update(status="passed",seconds=time.perf_counter()-started,devices=[str(value) for value in jax.devices()])
write_result(output,report)
print(json.dumps(dict(status=report["status"],checks=report["checks"],seconds=report["seconds"])))
