"""Check the available CUDA backend and native masked-column derivatives."""
from pathlib import Path
import hashlib
import os
import time
import traceback

os.environ.update(
    JAX_PLATFORMS="cuda",
    XLA_PYTHON_CLIENT_PREALLOCATE="false",
    JAX_COMPILATION_CACHE_DIR=str(Path('.cache/optimization-debug/resume/jax-gpu').resolve()),
)
from benchmarks.ad_demos.baseline import configure
configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.provenance import collect

root = Path(__file__).parent
output = root / "gpu-native-geometry-host-preflight.json"
assert not output.exists()
started = time.perf_counter()
report = dict(status="running", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    scope="CUDA availability and small native masked tridiagonal primal/JVP/VJP/finite-difference verification. No ocean geometry, GPU speedup or global memory fit is inferred.")
def save():
    report["seconds"] = time.perf_counter() - started
    write_result(output, report)
save()
try:
    assert jax.default_backend() == "gpu"
    report["devices"] = [str(device) for device in jax.devices()]
    report["provenance"] = collect(dict(setup="acc", device="gpu"), source_directory=root / "gpu-native-geometry-host-preflight-sources")
    from veros.core.special.tdma_ import tdma, HAS_GPU_EXT
    assert HAS_GPU_EXT
    shape = (8, 6, 16)
    bottom = np.arange(48).reshape(8, 6) % 17
    level = np.arange(16)
    mask = level >= bottom[..., None]
    edge = level == bottom[..., None]
    a, c = jnp.full(shape, -0.2), jnp.full(shape, -0.1)
    base = jnp.sin(jnp.arange(np.prod(shape)).reshape(shape) / 7)
    def solve(z):
        return tdma(a, jnp.full(shape, 2.0) + 0.1*z, c, base + z, jnp.asarray(mask), jnp.asarray(edge))
    def objective(z):
        return jnp.sum(solve(z)**2)
    z = jnp.asarray(0.3, dtype=jnp.float64)
    solution = np.asarray(jax.jit(solve)(z))
    expected = np.zeros(shape)
    for index in np.ndindex(shape[:2]):
        start = bottom[index]
        if start == shape[-1]:
            continue
        count = shape[-1] - start
        matrix = np.diag(np.full(count, 2.03)) + np.diag(np.full(count-1, -0.2), -1) + np.diag(np.full(count-1, -0.1), 1)
        expected[index][start:] = np.linalg.solve(matrix, np.asarray(base)[index][start:] + 0.3)
    np.testing.assert_allclose(solution, expected, rtol=1e-12, atol=1e-12)
    value, tangent = jax.jvp(objective, (z,), (jnp.ones_like(z),))
    gradient = jax.grad(objective)(z)
    np.testing.assert_allclose(tangent, gradient, rtol=1e-12, atol=1e-12)
    samples = []
    for epsilon in (1e-4, 1e-5):
        difference = float((objective(z+epsilon)-objective(z-epsilon))/(2*epsilon))
        np.testing.assert_allclose(tangent, difference, rtol=1e-7, atol=1e-7)
        samples.append(dict(epsilon=epsilon, finite_difference=difference))
    report.update(status="passed", backend=jax.default_backend(), dtype=str(z.dtype), primal_maximum_error=float(np.max(abs(solution-expected))), value=float(value), tangent=float(tangent), gradient=float(gradient), samples=samples)
except Exception as error:
    report.update(status="error", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    save()
    raise
save()
print(report["status"],report["seconds"])
