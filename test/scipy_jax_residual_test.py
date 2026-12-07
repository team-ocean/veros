"""The iterative fallback must satisfy both physical and sensitivity accuracy."""

import numpy as np
import pytest


@pytest.fixture
def require_jax():
    from veros import runtime_settings, runtime_state

    if runtime_settings.backend != "jax":
        pytest.skip("JAX linear solver requires the JAX backend")
    runtime_state.backend_module


def identity_solver(monkeypatch, bias, fallback_bias=0.0):
    import jax.numpy as jnp
    from jax.scipy.sparse import linalg
    from veros.core.external.solvers.scipy_jax import JAXSciPySolver

    def approximate(operator, value, **kwargs):
        return value + bias, None

    def fallback(operator, value, **kwargs):
        return value + fallback_bias, None

    monkeypatch.setattr(linalg, "bicgstab", approximate)
    monkeypatch.setattr(linalg, "gmres", fallback)
    solver = object.__new__(JAXSciPySolver)
    coefficients = ((jnp.ones((2, 2)),), jnp.ones((2, 2), dtype=bool), jnp.ones((2, 2)))
    solver._set_coefficients(coefficients[0], ((0, 0),), coefficients[1], coefficients[2])
    return solver, coefficients


@pytest.mark.parametrize("amplitude,bias", ((1e8, 1e-10), (1e-100, 1e-5), (1e-200, 1e-5), (0.0, 1e-10)))
def test_fallback_preserves_absolute_and_small_rhs_accuracy(require_jax, monkeypatch, amplitude, bias):
    import jax
    import jax.numpy as jnp
    from veros.routines import tracing_context

    solver, coefficients = identity_solver(monkeypatch, bias)

    def solution(point):
        rhs = jnp.full((2, 2), amplitude) * point
        with tracing_context():
            value, converged = solver._linear_solve(rhs, jnp.zeros_like(rhs), coefficients)
        return value, converged

    value, converged = solution(jnp.asarray(1.0))
    assert bool(converged)
    np.testing.assert_allclose(value, amplitude, rtol=1e-12, atol=0)
    _, tangent = jax.jvp(lambda point: solution(point)[0], (jnp.asarray(1.0),), (jnp.asarray(1.0),))
    np.testing.assert_allclose(tangent, amplitude, rtol=1e-12, atol=0)
    transpose = jax.vjp(lambda point: solution(point)[0], jnp.asarray(1.0))[1](jnp.ones((2, 2)))[0]
    np.testing.assert_allclose(transpose, 4 * amplitude, rtol=1e-8, atol=0)


def test_unsuccessful_fallback_retains_the_failed_residual_gate(require_jax, monkeypatch):
    import jax.numpy as jnp
    from veros.routines import tracing_context

    solver, coefficients = identity_solver(monkeypatch, 1e-10, fallback_bias=1e-10)
    rhs = jnp.full((2, 2), 1e8)
    with tracing_context():
        _, converged = solver._linear_solve(rhs, jnp.zeros_like(rhs), coefficients)
    assert not bool(converged)


@pytest.mark.parametrize("amplitude", (1.0, 1e8, 1e-100))
def test_geometry_coefficients_and_boundary_pullback(require_jax, amplitude):
    import jax
    import jax.numpy as jnp
    from veros.core.external.solvers.scipy_jax import JAXSciPySolver
    from veros.routines import tracing_context

    base = np.array([[1.0, 0.0, 0.0, 0.0], [-0.4, 2.0, -0.3, 0.0], [0.0, -0.2, 3.0, -0.7], [0.0, 0.0, -0.1, 2.5]])
    change = np.array([[0.0, 0.0, 0.0, 0.0], [0.1, 0.2, -0.1, 0.0], [0.0, 0.03, -0.1, 0.02], [0.0, 0.0, -0.02, 0.1]])
    forcing = np.array([0.0, 0.2, -0.4, 0.8])
    forcing_change = np.array([0.0, -0.3, 0.7, 0.1])
    mask = jnp.array([[False, True, True, True]])
    offsets = ((0, 0), (0, 1), (0, -1))
    solver = object.__new__(JAXSciPySolver)
    solver._set_coefficients((jnp.ones((1, 4)),) * 3, offsets, mask, jnp.ones((1, 4)))

    def solve(point):
        matrix = jnp.asarray(base) + point * jnp.asarray(change)
        scale = 1 / jnp.diag(matrix)
        diagonals = (
            jnp.diag(matrix),
            jnp.concatenate((jnp.diag(matrix, 1), jnp.zeros(1))),
            jnp.concatenate((jnp.zeros(1), jnp.diag(matrix, -1))),
        )
        coefficients = (tuple((value * scale)[None, :] for value in diagonals), mask, scale[None, :])
        rhs = amplitude * (jnp.asarray(forcing) + point * jnp.asarray(forcing_change))[None, :]
        boundary = jnp.full((1, 4), amplitude * (0.6 + 0.2 * point))
        with tracing_context():
            return solver._linear_solve(rhs, boundary, coefficients)

    point = 0.13
    matrix = base + point * change
    rhs = forcing + point * forcing_change
    rhs[0] = 0.6 + 0.2 * point
    rhs_change = forcing_change.copy()
    rhs_change[0] = 0.2
    expected = np.linalg.solve(matrix, rhs)
    expected_tangent = np.linalg.solve(matrix, rhs_change - change @ expected)
    value, converged = jax.jit(solve)(jnp.asarray(point))
    assert bool(converged)
    np.testing.assert_allclose(np.asarray(value).ravel() / amplitude, expected, rtol=1e-10, atol=1e-12)

    def function(value):
        return solve(value)[0]

    _, tangent = jax.jit(lambda value: jax.jvp(function, (value,), (jnp.ones_like(value),)))(jnp.asarray(point))
    np.testing.assert_allclose(np.asarray(tangent).ravel() / amplitude, expected_tangent, rtol=1e-9, atol=1e-12)
    seed = jnp.array([[0.3, -0.4, 0.7, 0.2]])
    gradient = jax.jit(jax.grad(lambda value: jnp.vdot(seed, function(value))))(jnp.asarray(point))
    expected_contraction = float(np.asarray(seed).ravel() @ expected_tangent)
    np.testing.assert_allclose(float(gradient) / amplitude, expected_contraction, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(
        float(gradient) / amplitude, float(jnp.vdot(seed, tangent)) / amplitude, rtol=1e-9, atol=1e-12
    )
