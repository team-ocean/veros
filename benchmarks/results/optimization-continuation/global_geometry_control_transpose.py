"""Use the complete small control Jacobian for the global grid objective."""
from pathlib import Path
import ast
import hashlib
import json
import time
import zipfile
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax.numpy as jnp
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.finite_response import ControlObjective
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

root=Path(__file__).parent;output=root/'global-geometry-control-transpose.json';assert not output.exists()
parent=root/'global-geometry-reference-products.json';prior=json.loads(parent.read_text())
assert prior['phase']=='transpose'and all(c['passed']for c in prior['checks'])
started=time.perf_counter()
def ref(path):return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
report=dict(status='running',phase='source_validation',config=prior['config'],parent=ref(parent),producer=ref(Path(__file__)),
    provenance=collect(prior['config'],source_directory=root/(output.stem+'-sources')),checks=[],
    gradient_method=ControlObjective.gradient_method,control_count=1,full_state_vjp_verified=False,
    resource_stops=[ref(root/(name+'-guard.json'))for name in ('global-geometry-reference-products','global-geometry-reference-transpose')],
    scope='One-control global grid-design VJP from its complete streamed control Jacobian, with unchanged-operator JVP and independent finite-difference lineage. Native fine-state checkpoint adjoints pass the small basin fixture; the full global fine-state VJP remains memory limited. No complete geometry case acceptance is inferred.')
def save():report['seconds']=time.perf_counter()-started;write_result(output,report)
def check(name,passed,detail=None):
    report['checks'].append(dict(name=name,passed=bool(passed),detail=detail));save()
    if not passed:raise AssertionError(name)
save()
try:
    sources=report['provenance']['source_sha256'];old=prior['provenance']['source_sha256']
    required=[name for name in sources if name.startswith('veros/')]
    required+=['benchmarks/ad_demos/'+name+'.py'for name in ('geometry_reference','grid_reference','research_ocean','matrix')]
    assert all(sources[name]==old[name]for name in required)
    name='benchmarks/ad_demos/geometry_response.py'
    with zipfile.ZipFile(prior['provenance']['source_snapshot'])as archive:before=ast.parse(archive.read(name))
    after=ast.parse(Path(name).read_bytes())
    def methods(tree):
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='FiniteGeometryError')
        return {n.name:ast.dump(n)for n in cls.body if isinstance(n,ast.FunctionDef)}
    a,b=methods(before),methods(after);unchanged=('evaluate','jvp','operator_change','transformed','activate')
    assert all(a[n]==b[n]for n in unchanged)
    report['source_reuse']=dict(unchanged_sources=required,unchanged_methods=list(unchanged))
    ocean=ResearchOcean(report['config'],CASES['geometry_trajectory'])
    def result(z):
        carry,parameters=ocean.controls(jnp.zeros(16).at[14].set(z[0]))
        return ocean.prepared.grid_reference_error(carry,parameters=parameters,refinement=2,response='trajectory',steps=1)
    point=jnp.asarray([.2]);report['phase']='canonical_reference';save()
    value=result(point)
    check('same canonical independent reference',np.isclose(float(value['error']),prior['initial']['error'],rtol=1e-12,atol=1e-12),float(value['error']))
    objective=ControlObjective(lambda z:result(z)['error'])
    report['phase']='control_transpose';save()
    primal,gradient=objective.vjp(point,jnp.asarray(1.))
    report['gradient']=np.asarray(gradient).tolist();report['control_jvp_count']=point.size
    check('control transpose canonical primal',np.isclose(primal,value['error'],rtol=1e-12,atol=1e-12),float(primal))
    tangent=prior['tangent'];error=float(abs(gradient[0]-tangent)/max(abs(tangent),abs(float(gradient[0])),1.))
    check('complete control transpose matches directional product',np.isfinite(error)and error<1e-8,dict(tangent=tangent,transpose=float(gradient[0]),relative_error=error))
    samples=[dict(sample,transpose_match=bool(np.isclose(sample['difference'],float(gradient[0]),rtol=2e-3,atol=1e-8)))for sample in prior['samples']]
    report['independent_finite_differences']=samples
    check('two independent control-gradient finite differences',sum(s['transpose_match']for s in samples)>=2,samples)
    report.update(status='passed',phase='complete')
except Exception as error:
    import traceback
    report.update(status='error',error=dict(type=type(error).__name__,message=str(error)),traceback=traceback.format_exc());save();raise
save();print(dict(status=report['status'],seconds=report['seconds'],checks=report['checks']))
