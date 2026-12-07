"""Resume only the resource-stopped global reference transpose with source checks."""
from pathlib import Path
import ast
import hashlib
import json
import time
import zipfile
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

root=Path(__file__).parent;output=root/'global-geometry-reference-transpose.json';assert not output.exists()
parent=root/'global-geometry-reference-products.json';prior=json.loads(parent.read_text())
assert prior['phase']=='transpose' and all(c['passed']for c in prior['checks'])
guard=root/'global-geometry-reference-products-guard.json';assert json.loads(guard.read_text())['status']=='resource_stop'
started=time.perf_counter()
def reference(path):return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
report=dict(status='running',phase='source_validation',config=prior['config'],parent=reference(parent),parent_guard=reference(guard),producer=reference(Path(__file__)),
            provenance=collect(prior['config'],source_directory=root/(output.stem+'-sources')),checks=[],stages=[],
            scope='Resume the stopped global independent-reference reverse product with per-stage graph releases. Reuse original JVP/finite differences only after unchanged numerical source/method and canonical-primal checks. No full geometry case acceptance.')
def save():report['seconds']=time.perf_counter()-started;write_result(output,report)
def check(name,passed,detail=None):
    report['checks'].append(dict(name=name,passed=bool(passed),detail=detail));save()
    if not passed:raise AssertionError(name)
def progress(stage):
    report['phase']=stage;report['stages'].append(dict(stage=stage,seconds=time.perf_counter()-started));save()
save()
try:
    sources=report['provenance']['source_sha256'];old_sources=prior['provenance']['source_sha256']
    required=[name for name in sources if name.startswith('veros/')]
    required+=['benchmarks/ad_demos/'+name+'.py'for name in ('geometry_reference','grid_reference','research_ocean','matrix')]
    assert all(sources[name]==old_sources[name]for name in required)
    name='benchmarks/ad_demos/geometry_response.py'
    with zipfile.ZipFile(prior['provenance']['source_snapshot'])as archive:
        old=ast.parse(archive.read(name))
    new=ast.parse(Path(name).read_bytes())
    def methods(tree):
        owner=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='FiniteGeometryError')
        return {n.name:ast.dump(n)for n in owner.body if isinstance(n,ast.FunctionDef)}
    a,b=methods(old),methods(new)
    unchanged=('evaluate','jvp','operator_change','transformed','activate')
    assert all(a[name]==b[name]for name in unchanged)
    report['source_reuse']=dict(unchanged_sources=required,unchanged_methods=list(unchanged),reverse_change='Release completed projection, coarse/fine checkpoint and initialization executables between stages; retain products and original replay checks.')
    ocean=ResearchOcean(report['config'],CASES['geometry_trajectory']);ocean.geometry_reference_progress=progress
    def result(z):
        carry,parameters=ocean.controls(jnp.zeros(16).at[14].set(z[0]))
        return ocean.prepared.grid_reference_error(carry,parameters=parameters,refinement=2,response='trajectory',steps=1)
    point=jnp.asarray([.2]);progress('canonical_reference')
    value=result(point)
    check('same canonical native reference primal',np.isclose(float(value['error']),prior['initial']['error'],rtol=1e-12,atol=1e-12),dict(prior=prior['initial']['error'],current=float(value['error'])))
    progress('transpose')
    gradient=jax.grad(lambda z:result(z)['error'])(point)
    tangent=prior['tangent'];error=float(abs(gradient[0]-tangent)/max(abs(tangent),abs(float(gradient[0])),1.))
    check('checkpoint reference tangent transpose',np.isfinite(error)and error<1e-8,dict(tangent=tangent,adjoint=float(gradient[0]),relative_error=error))
    engine=next(iter(ocean._geometry_errors.values()))
    report['checkpoint_statistics']=engine.statistics;report['cache_releases']=engine.cache_releases
    check('both native checkpoint replays',len(engine.statistics)==2 and all(s['replay_relative_error']<1e-10 for s in engine.statistics))
    report.update(status='passed',phase='complete')
except Exception as error:
    import traceback
    report.update(status='error',error=dict(type=type(error).__name__,message=str(error)),traceback=traceback.format_exc());save();raise
save();print(dict(status=report['status'],seconds=report['seconds'],checks=report['checks'],stages=report['stages']))
