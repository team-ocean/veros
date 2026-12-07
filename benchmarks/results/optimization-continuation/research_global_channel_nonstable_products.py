"""Stage canonical production geometry products before a costly transpose."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure('cpu')
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.matrix import CASES

root = Path(__file__).parent
parent = root / 'research-global-channel-corrected-probe.json'
prior = json.loads(parent.read_text())
assert all(c['passed'] for c in prior['checks'])
assert json.loads((root / 'research-global-channel-corrected-probe-guard.json').read_text())['status'] == 'resource_stop'
output = root / 'research-global-channel-nonstable-products.json'
assert not output.exists()
started = time.perf_counter()
report = dict(status='running', phase='setup', config=dict(prior['config'],neutral_policy='nonstable'), checks=[], finite_differences=[],
              producer=dict(path=str(Path(__file__).resolve()),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
              parent=dict(path=str(parent.resolve()),sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
              provenance=collect(dict(prior['config'],neutral_policy='nonstable'),source_directory=root/(output.stem+'-sources')),
              scope='One-step global research geometry products with the declared opt-in nonstable neutral-slope policy through the production FiniteResponse provider, using canonical ordinary primals and product-switch cache release. Native setup/channel/forcing prefix evidence remains scoped to the parent; no full geometry matrix acceptance.')
used_sources = [name for name in report['provenance']['source_sha256'] if name.startswith('veros/')]
used_sources += ['benchmarks/ad_demos/'+name+'.py' for name in ('research_ocean','geometry_setup','responses','finite_response','matrix')]
changed = [name for name in used_sources if report['provenance']['source_sha256'][name] != prior['provenance']['source_sha256'][name]]
assert changed == ['veros/remapping.py'], changed
report['unchanged_operator_sources'] = [name for name in used_sources if name not in changed]
report['changed_operator_sources'] = {name: dict(before=prior['provenance']['source_sha256'][name], after=report['provenance']['source_sha256'][name]) for name in changed}

def save():
    report['seconds'] = time.perf_counter()-started
    write_result(output,report)

def check(name, passed, detail=None):
    report['checks'].append(dict(name=name,passed=bool(passed),detail=detail))
    save()
    if not passed: raise AssertionError(name)

save()
try:
    ocean = ResearchOcean(report['config'],CASES['geometry_trajectory'])
    response = Response(ocean,(12,13,14,15),report['config'])
    provider = response.finite_provider()
    point = jnp.zeros(4)
    direction = jnp.asarray([1.,-2.,.5,3.])/jnp.sqrt(14.25)
    report['phase'] = 'canonical_primal'
    save()
    ordinary = np.asarray(provider.values(point))
    check('canonical primal finite',np.all(np.isfinite(ordinary)))
    report['observations'] = ordinary.tolist()
    default = np.asarray(json.loads((root/'research-global-channel-remap-corrected-products.json').read_text())['observations'])
    report['default_primal_comparison'] = dict(max_absolute_difference=float(np.max(abs(ordinary-default))),relative_norm=float(np.linalg.norm(ordinary-default)/max(np.linalg.norm(default),1.)))
    report['phase'] = 'jvp'
    save()
    value,tangent = provider.jvp(point,direction)
    tangent = np.asarray(tangent)
    check('canonical tangent primal agreement',np.array_equal(np.asarray(value),ordinary),float(np.max(abs(np.asarray(value)-ordinary))))
    check('finite tangent',np.all(np.isfinite(tangent)))
    report['tangent'] = tangent.tolist()
    report['phase'] = 'finite_differences'
    save()
    matches = dict(heat=0,amoc=0,acc=0,full_observation_vector=0)
    for epsilon in (1e-4,1e-5,1e-6):
        difference = np.asarray((provider.values(point+epsilon*direction)-provider.values(point-epsilon*direction))/(2*epsilon))
        row = dict(epsilon=epsilon,scalars={})
        for name,index in (('heat',ocean.heat_index),('amoc',ocean.amoc_index),('acc',ocean.acc_index)):
            a,b = float(tangent[0,index]),float(difference[0,index])
            passed = bool(np.isclose(a,b,rtol=2e-3,atol=1e-8))
            matches[name] += passed
            row['scalars'][name] = dict(tangent=a,difference=b,passed=passed)
        relative=float(np.linalg.norm(tangent-difference)/max(np.linalg.norm(tangent),np.linalg.norm(difference),1e-8))
        row['full_relative_error'] = relative
        matches['full_observation_vector'] += np.isfinite(relative) and relative <= 2e-3
        report['finite_differences'].append(row)
        save()
    for name,count in matches.items():
        report['checks'].append(dict(name='two scalar finite differences '+name,passed=count>=2,detail=count))
    save()
    if all(c['passed'] for c in report['checks']):
        report['phase'] = 'transpose'
        save()
        seed = jnp.zeros_like(value).at[0,ocean.heat_index].set(1.).at[0,ocean.amoc_index].set(.2).at[0,ocean.acc_index].set(.1)
        transpose = provider.vjp(point,seed)
        left,right = float(np.sum(np.asarray(seed)*tangent)),float(transpose@direction)
        error = abs(left-right)/max(abs(left),abs(right),1.)
        check('one-step geometry tangent transpose',np.isfinite(error) and error<1e-9,dict(jvp=left,vjp=right,error=error))
        report['checkpoint_statistics'] = provider.statistics
    report['cache_releases'] = provider.cache_releases
    report['status'] = 'passed' if len(report['checks']) == 8 and all(c['passed'] for c in report['checks']) else 'failed'
    report['phase'] = 'complete'
except Exception as error:
    import traceback
    report.update(status='error',error=dict(type=type(error).__name__,message=str(error)),traceback=traceback.format_exc())
    save()
    raise
save()
print(dict(status=report['status'],seconds=report['seconds'],checks=report['checks']))
