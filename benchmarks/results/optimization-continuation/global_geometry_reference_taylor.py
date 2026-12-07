"""Audit the original Taylor gate using bound saved products and fresh forwards."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax.numpy as jnp
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result

root=Path(__file__).parent;output=root/'global-geometry-reference-taylor.json';assert not output.exists()
started=time.perf_counter()
def ref(path):return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
parent=root/'global-geometry-control-transpose.json';prior=json.loads(parent.read_text());assert prior['status']=='passed'
report=dict(status='running',phase='setup',config=prior['config'],parent=ref(parent),producer=ref(Path(__file__)),
    provenance=collect(prior['config'],source_directory=root/(output.stem+'-sources')),samples=[],checks=[],
    new_derivative_products=0,scope='Original finite-difference and Taylor criteria on fresh independent reference forwards at the saved startup point; the complete control gradient is reused only after source and canonical-primal checks. No full geometry case acceptance.')
def save():report['seconds']=time.perf_counter()-started;write_result(output,report)
save()
try:
    required=[n for n in report['provenance']['source_sha256']if n.startswith('veros/')]
    required+=['benchmarks/ad_demos/'+n+'.py'for n in ('geometry_reference','geometry_response','grid_reference','research_ocean','matrix','finite_response')]
    assert all(report['provenance']['source_sha256'][n]==prior['provenance']['source_sha256'][n]for n in required)
    report['unchanged_sources']=required
    ocean=ResearchOcean(report['config'],CASES['geometry_trajectory'])
    def function(z):
        carry,parameters=ocean.controls(jnp.zeros(16).at[14].set(z))
        return float(ocean.prepared.grid_reference_error(carry,parameters=parameters,refinement=2,response='trajectory',steps=1)['error'])
    point=.2;value=function(point)
    original=next(c['detail']for c in prior['checks']if c['name']=='same canonical independent reference')
    assert np.isclose(value,original,rtol=1e-12,atol=1e-12)
    derivative=prior['gradient'][0]
    report.update(value=value,derivative=derivative,phase='fresh_forwards');save()
    for epsilon in (1e-2,3e-3,1e-3,3e-4,1e-4):
        plus,minus=function(point+epsilon),function(point-epsilon)
        fd=(plus-minus)/(2*epsilon);remainder=abs(plus-value-epsilon*derivative)
        report['samples'].append(dict(epsilon=epsilon,plus=plus,minus=minus,difference=fd,
            matched=bool(np.isclose(fd,derivative,rtol=2e-3,atol=1e-8)),remainder=remainder));save()
    samples=report['samples']
    orders=[float(np.log(a['remainder']/b['remainder'])/np.log(a['epsilon']/b['epsilon']))if a['remainder']>1e-13 and b['remainder']>1e-13 else None for a,b in zip(samples[:-1],samples[1:])]
    plateau=sum(s['matched']for s in samples)>=2
    taylor=any(p is not None and 1.7<p<2.3 for p in orders)or max(s['remainder']for s in samples)<=1e-9*max(1,abs(value))
    report['checks']=[dict(name='finite-difference plateau',passed=plateau),dict(name='Taylor remainder',passed=taylor,detail=orders)]
    report.update(status='passed'if plateau and taylor else'failed',phase='complete')
except Exception as error:
    import traceback
    report.update(status='error',error=dict(type=type(error).__name__,message=str(error)),traceback=traceback.format_exc());save();raise
save();print(dict(status=report['status'],seconds=report['seconds'],checks=report['checks']))
