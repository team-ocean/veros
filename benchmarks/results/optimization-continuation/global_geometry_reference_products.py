"""Stage global independent-reference products before allocating the transpose."""
from pathlib import Path
import hashlib
import time
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

root=Path(__file__).parent;output=root/'global-geometry-reference-products.json';assert not output.exists()
started=time.perf_counter()
config=dict(setup='global_4deg',physics='default',mode='study',steps=1,spinup_steps=0,neutral_policy='nonstable',ram_checkpoints=4,disk_checkpoints=0,device='cpu')
report=dict(status='running',phase='setup',config=config,producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    provenance=collect(config,source_directory=root/(output.stem+'-sources')),checks=[],samples=[],
    scope='One coarse and two fine native steps through the public independent geometry-reference API. Scalar vertical-grid JVP and three finite differences precede checkpoint VJP. This does not establish full local or trajectory matrix acceptance or adjusted/statistical reference support.')
def save():report['seconds']=time.perf_counter()-started;write_result(output,report)
def check(name,passed,detail=None):
    report['checks'].append(dict(name=name,passed=bool(passed),detail=detail));save()
    if not passed:raise AssertionError(name)
save()
try:
    ocean=ResearchOcean(config,CASES['geometry_trajectory'])
    def result(z):
        carry,parameters=ocean.controls(jnp.zeros(16).at[14].set(z[0]))
        return ocean.prepared.grid_reference_error(carry,parameters=parameters,refinement=2,response='trajectory',steps=1)
    point=jnp.asarray([.2])
    report['phase']='canonical_reference';save()
    initial=result(point)
    report['initial']={k:np.asarray(v).tolist()for k,v in initial.items()}
    check('finite independently refined objective',np.isfinite(initial['error']),float(initial['error']))
    def function(z):return result(z)['error']
    report['phase']='jvp';save()
    value,tangent=jax.jvp(function,(point,),(jnp.ones_like(point),))
    check('canonical reference tangent primal',np.isclose(value,initial['error'],rtol=1e-12,atol=1e-12),dict(primal=float(initial['error']),transformed=float(value)))
    report['tangent']=float(tangent)
    report['phase']='finite_differences';save()
    matches=0
    for epsilon in (1e-3,3e-4,1e-4):
        fd=float((function(point+epsilon)-function(point-epsilon))/(2*epsilon))
        passed=bool(np.isclose(fd,tangent,rtol=2e-3,atol=1e-8));matches+=passed
        report['samples'].append(dict(epsilon=epsilon,difference=fd,passed=passed));save()
    check('two independent grid-error finite differences',matches>=2,matches)
    report['phase']='transpose';save()
    gradient=jax.grad(function)(point)
    error=float(abs(gradient[0]-tangent)/max(abs(float(tangent)),abs(float(gradient[0])),1.))
    check('checkpoint grid-error tangent transpose',np.isfinite(error)and error<1e-8,dict(tangent=float(tangent),adjoint=float(gradient[0]),relative_error=error))
    engine=next(iter(ocean._geometry_errors.values()))
    report['checkpoint_statistics']=engine.statistics
    report['cache_releases']=engine.cache_releases
    check('checkpoint native primal replay',all(s['replay_relative_error']<1e-10 for s in engine.statistics))
    report.update(status='passed',phase='complete')
except Exception as error:
    import traceback
    report.update(status='error',error=dict(type=type(error).__name__,message=str(error)),traceback=traceback.format_exc());save();raise
save();print(dict(status=report['status'],seconds=report['seconds'],checks=report['checks']))
