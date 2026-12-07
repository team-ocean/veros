"""Recoverable optimizer progress without additional numerical evaluations."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest


def test_descent_progress_preserves_evaluations_and_restarts_from_an_accepted_point():
    import jax.numpy as jnp
    from benchmarks.ad_demos.common import descend

    calls = []

    def objective(z):
        calls.append(1)
        return jnp.sum((z - jnp.array([0.1, 0.2])) ** 2)

    point = jnp.array([0.8, -0.1])
    expected, history = descend(objective, point, iterations=4, radius=1)
    expected_calls = len(calls)
    calls.clear()
    events = []
    actual, observed_history = descend(objective, point, iterations=4, radius=1, on_iteration=events.append)
    assert len(calls) == expected_calls
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(observed_history, history)
    checkpoint = next(event for event in events if event["stage"] == "accepted" and event["iteration"] == 2)
    final, remainder = descend(
        objective, jnp.asarray(checkpoint["controls"]), iterations=4 - checkpoint["iteration"], radius=1
    )
    np.testing.assert_array_equal(final, expected)
    np.testing.assert_array_equal(checkpoint["history"] + remainder, history)
    assert events[-1]["stage"] == "complete"
    assert len(checkpoint["history"]) == 2


def test_constrained_progress_does_not_evaluate_the_constraint_again():
    import jax.numpy as jnp
    from benchmarks.ad_demos.inverse import constrained_minimum

    calls = []

    def constraint(z):
        calls.append(1)
        return z[0] + 2 * z[1] - 0.5

    point = jnp.zeros(2)
    expected, before = constrained_minimum(constraint, point)
    count = len(calls)
    calls.clear()
    events = []
    evaluations = []
    actual, after = constrained_minimum(constraint, point, on_iteration=events.append, on_evaluation=evaluations.append)
    assert len(calls) == count
    np.testing.assert_array_equal(actual, expected)
    assert after == before
    assert events and all(event["stage"] in ("feasibility", "cost") for event in events)
    assert any(event["slack_sv"] is not None for event in events)
    assert evaluations
    for evaluation in evaluations:
        z = evaluation["controls"]
        np.testing.assert_allclose(evaluation["value"], z[0] + 2 * z[1] - 0.5)
        np.testing.assert_array_equal(evaluation["gradient"], [1, 2])


def test_forward_gradient_preserves_descent_and_constrained_solution():
    import jax
    import jax.numpy as jnp
    from benchmarks.ad_demos.common import descend
    from benchmarks.ad_demos.finite_response import forward_value_and_grad
    from benchmarks.ad_demos.inverse import constrained_minimum

    point = jnp.array([0.2, -0.3, 0.1])

    def objective(z):
        return jnp.sum(jnp.sin(z + 0.2) ** 2) + 0.1 * jnp.sum(z) ** 2

    actual = forward_value_and_grad(objective)(point)
    expected = jax.value_and_grad(objective)(point)
    for left, right in zip(actual, expected):
        np.testing.assert_allclose(left, right, rtol=1e-12, atol=1e-12)
    fit, history = descend(objective, point, radius=1)
    forward_fit, forward_history = descend(
        objective, point, radius=1, value_and_grad_fn=forward_value_and_grad(objective)
    )
    np.testing.assert_allclose(forward_fit, fit, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(forward_history, history, rtol=1e-12, atol=1e-12)

    def constraint(z):
        return jnp.sin(z[0]) + 2 * z[1] - z[2] ** 2 - 0.5

    optimum, diagnostic = constrained_minimum(constraint, point)
    forward_optimum, forward_diagnostic = constrained_minimum(
        constraint, point, value_and_grad_fn=forward_value_and_grad(constraint)
    )
    np.testing.assert_allclose(forward_optimum, optimum, rtol=1e-12, atol=1e-12)
    assert diagnostic["success"] and forward_diagnostic["success"]
    for name in ("slack_sv", "stationarity_residual", "complementarity"):
        np.testing.assert_allclose(forward_diagnostic[name], diagnostic[name], rtol=1e-10, atol=1e-12)


def test_completed_heat_stage_is_saved_before_a_later_optimizer_fails(monkeypatch):
    import jax.numpy as jnp
    from benchmarks.ad_demos.common import Checks
    from benchmarks.ad_demos import research

    count = 0

    def descent(function, point, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("interrupted event optimizer")
        kwargs["diagnostics"]["stopping"] = "iteration_limit"
        return jnp.array([0.1, 0, 0, 0]), [0.0, -0.1]

    monkeypatch.setattr(research, "descend", descent)
    response = SimpleNamespace(kind="statistics", indices=jnp.arange(4), full=lambda z: z)
    response.ocean = SimpleNamespace(heat_index=0, amoc_index=1, check_controls=lambda z, checks: None)
    response.values = lambda z, **kwargs: jnp.array([[z[0], 1.0], [0, 0], [0, 0]])
    response.function = lambda fn: lambda z: fn(response.values(z), z)
    response.audit = lambda fn, point, checks, forward: (float(fn(point)), jnp.ones_like(point))
    checks = Checks()
    snapshots = []
    checks.on_update = lambda: snapshots.append(deepcopy(checks.metrics))
    with pytest.raises(RuntimeError, match="interrupted event"):
        research.perturbation(response, checks)
    assert checks.metrics["heat_controls"] == [0.1, 0, 0, 0]
    assert checks.metrics["heat_loss_history"] == [0.0, -0.1]
    assert snapshots[0]["heat_optimizer"]["stopping"] == "iteration_limit"


def test_constraint_evaluations_survive_an_optimizer_interruption(monkeypatch):
    import jax.numpy as jnp
    from benchmarks.ad_demos.common import Checks
    from benchmarks.ad_demos import research

    monkeypatch.setattr(research, "descend", lambda function, point, **kwargs: (point, [0.0, -0.1]))

    def interrupted(constraint, point, **kwargs):
        kwargs["on_evaluation"](dict(stage="evaluation", controls=point.tolist(), value=-0.1, gradient=[1, 2, 3, 4]))
        kwargs["on_evaluation"](dict(stage="evaluation", controls=[0.1, 0, 0, 0], value=0.0, gradient=[2, 3, 4, 5]))
        raise RuntimeError("interrupted constraint optimizer")

    monkeypatch.setattr(research, "constrained_minimum", interrupted)
    response = SimpleNamespace(kind="statistics", indices=jnp.arange(4), full=lambda z: z)
    response.ocean = SimpleNamespace(heat_index=0, amoc_index=1, check_controls=lambda z, checks: None)
    response.values = lambda z, **kwargs: jnp.array([[z[0], 1.0], [0, 0], [0.2, 0]])
    response.function = lambda function: lambda z: function(response.values(z), z)
    response.audit = lambda function, point, checks, forward: (float(function(point)), jnp.ones_like(point))
    checks = Checks()
    snapshots = []
    checks.on_update = lambda: snapshots.append(deepcopy(checks.metrics))
    with pytest.raises(RuntimeError, match="interrupted constraint"):
        research.perturbation(response, checks)
    records = checks.metrics["perturbation_evaluations"]["constraint"]
    assert len(records) == 2
    assert records[0]["gradient"] == [1, 2, 3, 4]
    assert records[1]["controls"] == [0.1, 0, 0, 0]
    assert snapshots[-1]["perturbation_evaluations"]["constraint"] == records
