"""Matched physical passage initialization and equivalent opening volumes."""

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("jax_backend")


@pytest.fixture(autouse=True)
def ordinary_runtime():
    import jax
    from veros import runtime_settings

    if runtime_settings.backend != "jax":
        pytest.skip("full partial-cell simulations require serial JAX")
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    object.__setattr__(runtime_settings, "diskless_mode", True)
    object.__setattr__(runtime_settings, "linear_solver", "scipy_jax")
    object.__setattr__(runtime_settings, "mpi_comm", None)
    yield
    jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize("refinement", (1, 2))
def test_equal_physical_opening_and_analytic_initial_inventory(refinement):
    from benchmarks.ad_demos.passage_response import simulation

    model = simulation(175, refinement=refinement)
    vs = model.state.variables
    r = refinement
    depth = np.asarray(vs.ht[2:-2, 2:-2])
    expected = np.full((12 * r, 12 * r), 800.0)
    expected[6 * r : 7 * r] = 0
    expected[6 * r : 7 * r, 4 * r : 8 * r] = 175.0
    np.testing.assert_allclose(depth, expected, rtol=0, atol=1e-12)
    area = vs.dyt[2:-2, None] * vs.dzt * vs.hfacU[6 * r + 1, 2:-2]
    np.testing.assert_allclose(area.sum(), 40_000 * 175, rtol=1e-14)
    volume = vs.area_t[2:-2, 2:-2, None] * vs.dzt * vs.hfacT[2:-2, 2:-2]
    np.testing.assert_allclose(volume.sum(), 132 * 10_000**2 * 800 + 40_000 * 10_000 * 175, rtol=1e-14)
    x = np.asarray(vs.xt[2:-2])
    anomaly = np.where(x < 60_000, -0.5, np.where(x >= 70_000, 0.5, 0))
    column_heat = (10 + anomaly[:, None]) * expected - 0.001 * expected**2
    actual = np.sum(vs.temp[2:-2, 2:-2] * volume[..., None], axis=(0, 1, 2))
    expected_heat = np.sum(column_heat * vs.area_t[2:-2, 2:-2])
    np.testing.assert_allclose(actual, expected_heat, rtol=1e-14)
    np.testing.assert_allclose(
        np.sum(vs.salt[2:-2, 2:-2] * volume[..., None], axis=(0, 1, 2)), 35 * volume.sum(), rtol=1e-14
    )
    fraction = np.asarray(vs.hfacT)
    if r == 2:
        np.testing.assert_array_equal(fraction, vs.maskT.astype(float))
    else:
        assert np.any(fraction == 0.5)
    np.testing.assert_allclose(vs.xu[2] - vs.dxt[2], 0, atol=1e-12)
    np.testing.assert_allclose(vs.yu[2] - vs.dyt[2], 0, atol=1e-12)


def test_uniform_tracers_are_compatible_with_partial_geometry():
    from benchmarks.ad_demos.passage_response import simulation

    model = simulation(175, contrast_k=0, vertical_gradient=0)
    vs = model.state.variables
    np.testing.assert_array_equal(vs.temp, 10 * np.broadcast_to(vs.maskT[..., None], vs.temp.shape))
    for _ in range(8):
        model.step(model.state)
    for name in ("u", "v", "w"):
        np.testing.assert_allclose(getattr(vs, name), 0, rtol=0, atol=1e-12)


def test_first_step_storage_uses_the_input_pressure():
    from benchmarks.ad_demos.passage_response import simulation, diagnostics

    model = simulation()
    vs = model.state.variables
    previous = np.array(vs.psi[..., vs.tau])
    model.step(model.state)
    # Startup initializes all pressure slots to the new solution.
    np.testing.assert_array_equal(vs.psi[..., vs.tau], vs.psi[..., vs.taum1])
    flow = np.asarray(diagnostics(vs, previous_pressure=previous))
    assert abs(flow[2]) > 1e-3
    assert abs(flow[2] + flow[4]) <= 1e-5 * max(flow[0], flow[1], abs(flow[4]), 1e-6)
