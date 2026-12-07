"""Verify the pressure oracle on a nonsymmetric coefficient-dependent system."""

from pathlib import Path
import hashlib
import json

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import jax.numpy as jnp
import numpy as np
from pressure_sparse_lu_override import install
from veros.core.external.solvers.scipy_jax import JAXSciPySolver
from veros.routines import tracing_context

directory = Path(__file__).resolve().parent / "pressure-sparse-lu-smoke"
assert not directory.exists()
directory.mkdir()
records = []


def record(tag, rhs, solution, residual, diagonals, offsets):
    records.append(dict(tag=int(tag), residual_norm=float(np.linalg.norm(residual))))


oracle = install(directory, record)
base = np.array([[2., .3], [-.1, 1.5]])
change = np.array([[.2, -.1], [.04, .3]])
rhs, rhs_change = np.array([.7, -.3]), np.array([.2, .4])
seed = np.array([.3, -.7])
solver = object.__new__(JAXSciPySolver)
mask, scale = jnp.ones((1, 2), dtype=bool), jnp.ones((1, 2))
solver._set_coefficients((scale, scale, scale), ((0, 0), (0, 1), (0, -1)), mask, scale)


def solve(point):
    matrix = jnp.asarray(base) + point*jnp.asarray(change)
    diagonals = (jnp.diag(matrix)[None, :], jnp.array([[matrix[0, 1], 0.]]), jnp.array([[0., matrix[1, 0]]]))
    forcing = (jnp.asarray(rhs) + point*jnp.asarray(rhs_change))[None, :]
    with tracing_context():
        return solver._linear_solve(forcing, jnp.zeros_like(forcing), (diagonals, mask, scale))


point = .13
expected = np.linalg.solve(base+point*change, rhs+point*rhs_change)
expected_tangent = np.linalg.solve(base+point*change, rhs_change-change@expected)
value, converged = jax.jit(solve)(jnp.asarray(point))
_, tangent = jax.jit(lambda point: jax.jvp(lambda p: solve(p)[0], (point,), (jnp.ones_like(point),)))(jnp.asarray(point))
gradient = jax.jit(jax.grad(lambda point: jnp.vdot(jnp.asarray(seed), solve(point)[0].ravel())))(jnp.asarray(point))
jax.block_until_ready((value, tangent, gradient))
jax.effects_barrier()
assert bool(converged)
np.testing.assert_allclose(value.ravel(), expected, rtol=1e-12, atol=1e-13)
np.testing.assert_allclose(tangent.ravel(), expected_tangent, rtol=1e-12, atol=1e-13)
np.testing.assert_allclose(float(gradient), seed@expected_tangent, rtol=1e-12, atol=1e-13)
assert {row["tag"] for row in records} == {0, 1}
assert all(row["residual_norm"] < 1e-12 for row in records)
report = dict(status="passed", oracle=oracle, records=records, jvp_contraction=float(seed@np.asarray(tangent).ravel()),
              adjoint_contraction=float(gradient), independent_contraction=float(seed@expected_tangent),
              producer=dict(path=__file__, sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
              scope="Nonsymmetric native CPU operator with coefficient and RHS derivatives under JIT/JVP/VJP. "
                    "The independent sparse-LU callback and its transposition agree with a dense analytic solve. No ocean acceptance.")
(directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")
print("Sparse-LU pressure oracle passes native nonsymmetric primal/JVP/VJP checks.")
