"""Analytic and derivative checks for experimental shared-face quadrature."""

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("jax_backend")


@pytest.fixture(autouse=True)
def double_precision():
    import jax

    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def geometry(depths):
    import jax.numpy as jnp

    widths = jnp.array([80.0, 70.0, 60.0, 40.0])
    tops = jnp.cumsum(widths) - jnp.sum(widths)
    height = jnp.clip(depths[..., None] + tops, 0, widths)
    hu = jnp.pad(jnp.minimum(height[:-1], height[1:]), ((0, 1), (0, 0), (0, 0)))
    hv = jnp.pad(jnp.minimum(height[:, :-1], height[:, 1:]), ((0, 0), (0, 1), (0, 0)))
    return tops, height, hu, hv


def physical_pressure(intercept, slope, top, height):
    """Integrate -(intercept*z+slope*z**2/2) over a physical interval."""
    return -intercept * (top - height / 2) - slope / 2 * (top**2 - top * height + height**2 / 3)


@pytest.mark.parametrize("vertical_slope", (0.0, -0.003))
def test_horizontal_rest_and_physical_cell_pressures(vertical_slope):
    import jax.numpy as jnp
    from benchmarks.ad_demos.passage_pressure import face_average_pressure

    depths = jnp.array([[210.0, 250.0], [235.0, 210.0], [250.0, 235.0]])
    tops, height, hu, hv = geometry(depths)
    centers = tops - height / 2
    rho = (0.2 + vertical_slope * centers) * (height > 0)
    pressure, jump_u, jump_v = face_average_pressure(rho, height, hu, hv, tops, grav=1, rho0=1)
    expected = physical_pressure(0.2, vertical_slope, np.asarray(tops), np.asarray(height)) * (height > 0)
    np.testing.assert_allclose(pressure, expected, rtol=2e-15, atol=2e-14)
    np.testing.assert_allclose(jump_u, 0, rtol=0, atol=3e-14)
    np.testing.assert_allclose(jump_v, 0, rtol=0, atol=3e-14)


def test_affine_horizontal_density_uses_the_common_face_interval():
    import jax.numpy as jnp
    from benchmarks.ad_demos.passage_pressure import face_average_pressure

    tops, height, hu, hv = geometry(jnp.array([[210.0, 250.0], [235.0, 210.0], [250.0, 235.0]]))
    intercept = 0.2 + 0.01 * jnp.arange(3)[:, None, None] + 0.02 * jnp.arange(2)[None, :, None]
    rho = (intercept - 0.003 * (tops - height / 2)) * (height > 0)
    _, jump_u, jump_v = face_average_pressure(rho, height, hu, hv, tops, grav=1, rho0=1)
    expected_u = physical_pressure(intercept[1:], -0.003, tops, hu[:-1]) - physical_pressure(
        intercept[:-1], -0.003, tops, hu[:-1]
    )
    expected_v = physical_pressure(intercept[:, 1:], -0.003, tops, hv[:, :-1]) - physical_pressure(
        intercept[:, :-1], -0.003, tops, hv[:, :-1]
    )
    np.testing.assert_allclose(jump_u[:-1], expected_u, rtol=2e-13, atol=3e-14)
    np.testing.assert_allclose(jump_v[:, :-1], expected_v, rtol=2e-13, atol=3e-14)


def test_single_wet_layer_and_dry_faces_have_finite_zero_slope_fallback():
    import jax.numpy as jnp
    from benchmarks.ad_demos.passage_pressure import face_average_pressure

    tops, height, hu, hv = geometry(jnp.array([[20.0, 0.0], [40.0, 20.0]]))
    pressure, jump_u, jump_v = face_average_pressure(0.2 * (height > 0), height, hu, hv, tops, grav=1, rho0=1)
    np.testing.assert_allclose(pressure, 0.2 * (height / 2 - tops) * (height > 0), atol=1e-15)
    np.testing.assert_allclose(jump_u, 0, atol=1e-15)
    np.testing.assert_allclose(jump_v, 0, atol=1e-15)
    assert all(np.isfinite(value).all() for value in (pressure, jump_u, jump_v))


def test_density_and_geometry_products_match_transpose_and_ordinary_differences():
    import jax
    import jax.numpy as jnp
    from benchmarks.ad_demos.passage_pressure import face_average_pressure

    def function(control):
        depths = jnp.array([[210.0, 245.0], [235.0, 215.0]]) + control[0] * jnp.array([[2.0, -1], [1, -2]])
        tops, height, hu, hv = geometry(depths)
        rho = (0.2 - 0.003 * (tops - height / 2) + control[1] * jnp.array([[0.01, 0.02], [-0.02, 0.03]])[..., None])
        return jnp.concatenate([value.ravel() for value in face_average_pressure(rho, height, hu, hv, tops)])

    point, direction = jnp.array([0.2, 0.3]), jnp.array([0.7, -0.2])
    value, tangent = jax.jvp(function, (point,), (direction,))
    weight = jnp.sin(jnp.arange(value.size))
    gradient = jax.vjp(function, point)[1](weight)[0]
    np.testing.assert_allclose(jnp.vdot(tangent, weight), jnp.vdot(direction, gradient), rtol=1e-12, atol=1e-14)
    assert np.linalg.norm(tangent) > 1e-4
    for epsilon in (1e-2, 1e-3):
        difference = (function(point + epsilon * direction) - function(point - epsilon * direction)) / (2 * epsilon)
        np.testing.assert_allclose(difference, tangent, rtol=1e-7, atol=1e-11)
