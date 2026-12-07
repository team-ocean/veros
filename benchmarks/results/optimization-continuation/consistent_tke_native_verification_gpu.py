"""Verify native implicit derivatives before integrating proposed TKE kernels."""

from pathlib import Path
import hashlib
import json
import time

import os, sys
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_COMPILATION_CACHE_DIR='/home/dion/codes/veros/.cache/optimization-debug/resume/jax-gpu')
sys.path.insert(0,'/home/dion/codes/veros/benchmarks/results/optimization-continuation/consistent-tke-stage-native-islands/physics')

from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from veros.routines import tracing_context
from consistent_tke_column_reference import redistribute as reference_allocate, damped_column as reference_column
from consistent_tke_native_kernels import redistribute, damped_column

root = Path(__file__).resolve().parent
output = root / "consistent-tke-native-verification-gpu.json"
assert not output.exists()
parent = root / "consistent-tke-reference-verification.json"
prior = json.loads(parent.read_text())
assert prior["status"] == "passed"
assert hashlib.sha256(Path(prior["helper"]["path"]).read_bytes()).hexdigest() == prior["helper"]["sha256"]
assert jax.devices()[0].platform == "gpu"
started = time.perf_counter()
rng = np.random.default_rng(126)
energy = jnp.asarray(rng.uniform(-1e-6, 1e-6, size=(4, 5, 15)))
volume = jnp.asarray(rng.uniform(0.1, 1, size=energy.shape))
energy_direction = jnp.asarray(rng.uniform(-1e-7, 1e-7, size=energy.shape))
volume_direction = 0.01 * volume
allocation_checks = []
for power in (-1e-9, 0, 1e-9):

    def allocation(z):
        with tracing_context():
            return redistribute(power + z * 1e-11, energy + z * energy_direction, volume + z * volume_direction, 1800.0)

    value, tangent = jax.jvp(allocation, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    expected = reference_allocate(power, np.asarray(energy), np.asarray(volume), 1800.0)[0]
    np.testing.assert_allclose(value, expected, rtol=1e-12, atol=1e-24)
    np.testing.assert_allclose(jnp.sum(volume * value), power, rtol=1e-12, atol=1e-23)
    np.testing.assert_allclose(jnp.sum(volume * tangent + volume_direction * value), 1e-11, rtol=1e-12, atol=1e-23)
    seed = jnp.asarray(rng.normal(size=energy.shape))
    transpose = jax.vjp(allocation, jnp.asarray(0.0))[1](seed)[0]
    np.testing.assert_allclose(jnp.vdot(seed, tangent), transpose, rtol=1e-12, atol=1e-22)
    np.testing.assert_allclose(jax.jit(allocation)(jnp.asarray(0.0)), value, rtol=1e-12, atol=1e-24)
    for epsilon in (1e-3, 1e-4):
        fd = (allocation(epsilon) - allocation(-epsilon)) / (2 * epsilon)
        np.testing.assert_allclose(tangent, fd, rtol=2e-5, atol=1e-17)
    allocation_checks.append(dict(power=power, conservation_error=float(abs(jnp.sum(volume * value) - power))))

shape = (2, 3, 15)
bottom = np.array([[0, 2, 14], [4, 14, 0]])
water = np.arange(15) >= bottom[..., None]
edge = np.arange(15) == bottom[..., None]
widths = rng.uniform(0.5, 2, size=shape)
conductance = rng.uniform(0.01, 1, size=(2, 3, 14))
lower, upper = np.zeros(shape), np.zeros(shape)
lower[..., 1:] = -conductance / widths[..., 1:]
upper[..., :-1] = -conductance / widths[..., :-1]
diagonal = 1 - lower - upper
diagonal_edge = diagonal + lower
rhs = rng.uniform(-1, 1, size=shape)
rates = rng.uniform(0.01, 4, size=shape)
rhs_direction = rng.uniform(-0.1, 0.1, size=shape)
rates_direction = rng.uniform(-0.1, 0.1, size=shape)
arrays = tuple(jnp.asarray(value) for value in (lower, diagonal, upper, rhs, water, edge, diagonal_edge, rates))


def column(z):
    with tracing_context():
        return damped_column(*arrays[:3], arrays[3] + z * rhs_direction, *arrays[4:7], arrays[7] + z * rates_direction)


value, tangent = jax.jvp(column, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
reference_errors = []
for i, j in np.ndindex(bottom.shape):
    first = bottom[i, j]
    matrix = np.diag(diagonal[i, j, first:])
    matrix[0, 0] = diagonal_edge[i, j, first]
    if 15 - first > 1:
        matrix += np.diag(lower[i, j, first + 1 :], -1) + np.diag(upper[i, j, first:-1], 1)
    expected, correction, info = reference_column(matrix, rates[i, j, first:], rhs[i, j, first:])
    np.testing.assert_allclose(value[0][i, j, first:], expected, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(value[1][i, j], correction, rtol=1e-12, atol=1e-13)
    reference_errors.append(float(np.max(abs(np.asarray(value[0][i, j, first:]) - expected))))
seed = tuple(jnp.asarray(rng.normal(size=x.shape)) for x in value)
transpose = jax.vjp(column, jnp.asarray(0.0))[1](seed)[0]
np.testing.assert_allclose(sum(jnp.vdot(x, y) for x, y in zip(seed, tangent)), transpose, rtol=1e-12, atol=1e-12)
for epsilon in (1e-4, 1e-5):
    positive, negative = column(epsilon), column(-epsilon)
    for derivative, plus, minus in zip(tangent, positive, negative):
        np.testing.assert_allclose(derivative, (plus - minus) / (2 * epsilon), rtol=1e-7, atol=1e-9)
compiled = jax.jit(column)(jnp.asarray(0.0))
for first, second in zip(compiled, value):
    np.testing.assert_allclose(first, second, rtol=1e-12, atol=1e-13)

report = dict(
    status="passed",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    parent=dict(path=str(parent), sha256=hashlib.sha256(parent.read_bytes()).hexdigest()),
    helper=dict(
        path=str(root / "consistent_tke_native_kernels.py"),
        sha256=hashlib.sha256((root / "consistent_tke_native_kernels.py").read_bytes()).hexdigest(),
    ),
    physics_parent={'path': 'benchmarks/results/optimization-continuation/consistent-tke-stage-native-islands/result.json', 'sha256': '41384985f056c9b36132450b6c09403e075ca4f99a51f87ea121d0d864aafa41'},
    device=str(jax.devices()[0]),
    device_kind=jax.devices()[0].device_kind,
    allocation=allocation_checks,
    native_column_reference_errors=reference_errors,
    new_ocean_evaluations=0,
    adopted=False,
    scope="Native TDMA/JAX implementation of the proposed column equations, independent NumPy/convex "
    "reference agreement, conservation, geometry-aware allocation JVP/VJP/FD and column JVP/VJP/FD/JIT. "
    "Full native physics integration and ocean trajectory acceptance remain unverified.",
    seconds=time.perf_counter() - started,
)
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(status=report["status"], seconds=report["seconds"], max_column_error=max(reference_errors))))
