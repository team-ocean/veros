from pathlib import Path
import hashlib
import json
import time
import numpy as np
from benchmarks.ad_demos.baseline import configure
configure('gpu')
import jax
import jax.numpy as jnp
from benchmarks.ad_demos.common import Checks
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response
from benchmarks.ad_demos.research import control_indices
from benchmarks.ad_demos.matrix import CASES

root = Path('benchmarks/results/optimization-m1/completion-verification')
path = root/'public-step-fit-jacobian.json'
source = root/'fit-jacobian.json'
reference = json.loads(source.read_text())
point = jnp.asarray(reference['point'])
config = reference['config']
report = dict(status='running', config=config, provenance=collect(config, source_directory=root/'sources'), probe_source_snapshot=__file__, probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), reference_report=dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest()), point=point.tolist(), change='Grouped linearization uses the public compiled timestep.')
for name, sha in reference['provenance']['source_sha256'].items():
    assert report['provenance']['source_sha256'][name] == sha, name
start = time.perf_counter()
def save():
    report['seconds'] = time.perf_counter()-start
    write_result(path, report)
checks = Checks(on_update=save)
report.update(checks=checks.items, metrics=checks.metrics)
save()
case = CASES['estimation_trajectory']
ocean = ResearchOcean(config, case)
response = Response(ocean, control_indices(case), config)
canonical = response.values(point)
original_primal = next(c for c in reference['checks'] if c['name']=='grouped canonical primal')['detail']['expected']
checks.close('ordinary primal matches reference', canonical, jnp.asarray(original_primal), rtol=1e-10)
expected = jnp.asarray(next(c for c in reference['checks'] if c['name']=='grouped independent Jacobian at fitted controls')['detail']['expected'])
original_step = ocean.prepared._step
ocean.prepared._step = ocean.prepared.step
values, matrix = response.finite_provider().jacobian(point)
jax.block_until_ready((values, matrix))
ocean.prepared._step = original_step
checks.close('public-step grouped canonical primal', values, canonical, rtol=1e-10)
checks.close('public-step grouped independent Jacobian', matrix, expected, rtol=1e-5)
seed = jnp.sin(jnp.arange(values.size)).reshape(values.shape)
adjoint = response.vjp(point, seed)
checks.close('public-step grouped adjoint', jnp.sum(matrix*seed,axis=(1,2)), adjoint, rtol=1e-5)
direction = jnp.arange(1, point.size+1, dtype=point.dtype)
direction /= jnp.linalg.norm(direction)
ad = float(reference['metrics']['directional_ad'])
samples = []
for epsilon in (3e-7, 1e-7, 3e-8, 1e-8):
    plus = float(jnp.sum(seed*response.values(point+epsilon*direction)))
    minus = float(jnp.sum(seed*response.values(point-epsilon*direction)))
    fd = (plus-minus)/(2*epsilon)
    samples.append(dict(epsilon=epsilon,plus=plus,minus=minus,derivative=fd,passed=bool(np.isclose(fd,ad,rtol=2e-3,atol=1e-8))))
    checks.metrics.update(individual_directional_ad=ad, finite_difference_samples=samples)
    save()
checks.require('individual fitted-control smaller-scale plateau', sum(s['passed'] for s in samples)>=2, dict(ad=ad,samples=samples))
report['status'] = 'passed' if all(c['passed'] for c in checks.items) else 'failed'
save()
