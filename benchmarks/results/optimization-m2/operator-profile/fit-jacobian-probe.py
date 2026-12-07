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
path = root/'fit-jacobian.json'
source = Path('benchmarks/results/optimization-m1/current-gpu-verification/estimation_trajectory.json')
previous = json.loads(source.read_text())
point = jnp.asarray(previous['metrics']['inverse_progress']['controls'])
config = dict(setup='global_4deg', physics='default', device='gpu', neutral_policy='nonstable', mode='acceptance', spinup_steps=360, steps=360, ram_checkpoints=16, disk_checkpoints=0)
report = dict(status='running', config=config, provenance=collect(config, source_directory=root/'sources'), probe_source_snapshot=__file__, probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), fit_report=dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest()), point=point.tolist())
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
individual = []
for index, basis in enumerate(jnp.eye(point.size)):
    value, product = response.jvp(point, basis)
    jax.block_until_ready((value, product))
    checks.close(f'individual canonical primal {index}', value, canonical, rtol=1e-10)
    individual.append(product)
    checks.metrics['completed_columns'] = index+1
    save()
expected = jnp.stack(individual)
values, grouped = response.finite_provider().jacobian(point)
jax.block_until_ready((values, grouped))
checks.close('grouped canonical primal', values, canonical, rtol=1e-10)
checks.close('grouped independent Jacobian at fitted controls', grouped, expected, rtol=1e-5)
seed = jnp.sin(jnp.arange(values.size)).reshape(values.shape)
adjoint = response.vjp(point, seed)
contraction = jnp.sum(grouped*seed, axis=(1, 2))
checks.close('grouped Jacobian adjoint at fitted controls', contraction, adjoint, rtol=1e-5)
direction = jnp.arange(1, point.size+1, dtype=point.dtype)
direction /= jnp.linalg.norm(direction)
_, tangent = response.jvp(point, direction)
ad = float(jnp.sum(seed*tangent))
samples = []
for epsilon in (1e-4, 1e-5, 1e-6):
    plus = float(jnp.sum(seed*response.values(point+epsilon*direction)))
    minus = float(jnp.sum(seed*response.values(point-epsilon*direction)))
    fd = (plus-minus)/(2*epsilon)
    samples.append(dict(epsilon=epsilon, plus=plus, minus=minus, derivative=fd, passed=bool(np.isclose(fd,ad,rtol=2e-3,atol=1e-8))))
    checks.metrics.update(directional_ad=ad, finite_difference_samples=samples)
    save()
checks.require('fitted-control finite-difference plateau', sum(s['passed'] for s in samples)>=2, dict(ad=ad, samples=samples))
report['status'] = 'passed' if all(c['passed'] for c in checks.items) else 'failed'
save()
