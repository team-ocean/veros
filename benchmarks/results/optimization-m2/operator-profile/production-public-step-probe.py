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
path = root/'production-public-step-jacobian.json'
source = root/'jacobian.json'
reference = json.loads(source.read_text())
point = jnp.zeros(8)
config = reference['config']
report = dict(status='running', config=config, provenance=collect(config, source_directory=root/'sources'), probe_source_snapshot=__file__, probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), reference_report=dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest()), point=point.tolist(), change='Production grouped linearization uses the public compiled timestep; independent reference JVP code is unchanged.')
for name, sha in reference['provenance']['source_sha256'].items():
    if name != 'benchmarks/ad_demos/finite_response.py':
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
original_primal = next(c for c in reference['checks'] if c['name']=='grouped/canonical primal')['detail']['expected']
checks.close('ordinary primal matches reference', canonical, jnp.asarray(original_primal), rtol=1e-10)
expected = jnp.asarray(next(c for c in reference['checks'] if c['name']=='grouped/individual Jacobian')['detail']['expected'])
values, matrix = response.finite_provider().jacobian(point)
jax.block_until_ready((values, matrix))
checks.close('public-step grouped canonical primal', values, canonical, rtol=1e-10)
checks.close('public-step grouped independent Jacobian', matrix, expected, rtol=1e-5)
seed = jnp.sin(jnp.arange(values.size)).reshape(values.shape)
adjoint = response.vjp(point, seed)
checks.close('public-step grouped adjoint', jnp.sum(matrix*seed,axis=(1,2)), adjoint, rtol=1e-5)
report['status'] = 'passed' if all(c['passed'] for c in checks.items) else 'failed'
save()
