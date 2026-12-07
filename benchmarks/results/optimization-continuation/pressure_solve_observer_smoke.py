"""Verify that native solve observations survive JIT and implicit transposition."""

from pathlib import Path
import hashlib
import json

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import jax.numpy as jnp
import numpy as np
from pressure_solve_observer import install
from veros.core.external.solvers.scipy_jax import JAXSciPySolver
from veros.routines import tracing_context

directory = Path(__file__).resolve().parent / "pressure-solve-observer-smoke"
assert not directory.exists()
directory.mkdir()
records = []


def record(tag, rhs, solution, residual, accepted, scale, candidate_norm, relative, physical, diags, mask, rhs_scale, offsets):
    records.append(dict(tag=int(tag), residual_norm=float(np.linalg.norm(residual)), bicgstab_accepted=bool(accepted)))


observer = install(directory, record)
solver = object.__new__(JAXSciPySolver)
coefficients = ((jnp.full((2, 2), 2.0),), jnp.ones((2, 2), dtype=bool), jnp.ones((2, 2)))
solver._set_coefficients(coefficients[0], ((0, 0),), coefficients[1], coefficients[2])


def solve(rhs):
    with tracing_context():
        return solver._linear_solve(rhs, jnp.zeros_like(rhs), coefficients)[0]


rhs = jnp.arange(1, 5, dtype=jnp.float64).reshape(2, 2)
value = jax.jit(solve)(rhs)
gradient = jax.jit(jax.grad(lambda rhs: jnp.sum(solve(rhs))))(rhs)
jax.block_until_ready((value, gradient))
jax.effects_barrier()
np.testing.assert_allclose(value, np.asarray(rhs)/2, rtol=1e-13, atol=1e-13)
np.testing.assert_allclose(gradient, 0.5, rtol=1e-13, atol=1e-13)
assert {row["tag"] for row in records} == {0, 1}
assert all(row["residual_norm"] < 1e-12 for row in records)
report = dict(status="passed", observer=observer, records=records,
              producer=dict(path=__file__, sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
              scope="Small native CPU solver check of observer effects and JIT/VJP propagation; no ocean evidence.")
(directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")
print("Native pressure observer records primal and transpose solves under JIT/VJP.")
