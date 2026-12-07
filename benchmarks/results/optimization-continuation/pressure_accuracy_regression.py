"""An accepted inexact solve can violate its implicit transpose identity."""

from pathlib import Path
import hashlib
import json

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.sparse import linalg
from pressure_accuracy_override import install
from veros.core.external.solvers.scipy_jax import JAXSciPySolver
from veros.routines import tracing_context

directory = Path(__file__).resolve().parent / "pressure-accuracy-regression"
assert not directory.exists()
directory.mkdir()
diagonal = jnp.array([[1.0, 1e-6]])
original_bicgstab, original_gmres = linalg.bicgstab, linalg.gmres


def inexact(operator, rhs, **kwargs):
    return (rhs + jnp.array([[0.0, 1e-10]])) / diagonal, None


def exact(operator, rhs, **kwargs):
    return rhs / diagonal, None


linalg.bicgstab, linalg.gmres = inexact, exact


def audit():
    solver = object.__new__(JAXSciPySolver)
    coefficients = ((diagonal,), jnp.ones((1, 2), dtype=bool), jnp.ones((1, 2)))
    solver._set_coefficients(coefficients[0], ((0, 0),), coefficients[1], coefficients[2])

    def solve(rhs):
        with tracing_context():
            return solver._linear_solve(rhs, jnp.zeros_like(rhs), coefficients)

    point, direction, seed = jnp.array([[1.0, 0.0]]), jnp.array([[1.0, 0.0]]), jnp.array([[0.0, 1.0]])
    value, converged = jax.jit(solve)(point)
    function = lambda rhs: solve(rhs)[0]
    _, product = jax.jvp(function, (point,), (direction,))
    gradient = jax.vjp(function, point)[1](seed)[0]
    forward, reverse = float(jnp.vdot(seed, product)), float(jnp.vdot(gradient, direction))
    return dict(primal=np.asarray(value).tolist(), physical_converged=bool(converged), jvp=forward, vjp=reverse,
                transpose_matches=bool(np.isclose(forward, reverse, rtol=1e-5, atol=1e-9)))


try:
    before = audit()
    assert before["physical_converged"] and not before["transpose_matches"]
    override = install(directory)
    jax.clear_caches()
    after = audit()
    assert after["physical_converged"] and after["transpose_matches"]
    np.testing.assert_allclose(after["primal"], [[1.0, 0.0]], rtol=1e-13, atol=1e-13)
    assert after["jvp"] == after["vjp"] == 0
finally:
    linalg.bicgstab, linalg.gmres = original_bicgstab, original_gmres
report = dict(status="passed", before=before, after=after, override=override,
              producer=dict(path=__file__, sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
              scope="Analytic diagonal system with a deliberately inexact BiCGSTAB return and exact fallback. The old "
                    "physical gate accepts both solves but implicit JVP/VJP disagree; tighter admission restores "
                    "the exact derivative. This demonstrates a possible failure mechanism, not the native cause.")
(directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")
print("Inexact-solve counterexample reproduced; tighter admission restores its exact transpose.")
