"""Physical comparison coordinates must not move with candidate vertical levels."""

from types import SimpleNamespace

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


def test_region_intersections_add_under_refinement_and_across_longitude_seam():
    import jax.numpy as jnp
    from benchmarks.ad_demos.fixed_grid import regional_areas

    settings = SimpleNamespace(coord_degree=True, radius=6_370_000.0, degtom=6_370_000.0 * np.pi / 180)

    def grid(refinement):
        x = jnp.arange(360 * refinement) / refinement + 1 / refinement
        y = jnp.arange(160 * refinement) / refinement - 79 + 1 / refinement
        return SimpleNamespace(
            xu=jnp.pad(x, (2, 2)),
            yu=jnp.pad(y, (2, 2)),
            dxt=jnp.full(x.size + 4, settings.degtom / refinement),
            dyt=jnp.full(y.size + 4, settings.degtom / refinement),
        )

    boxes = [(-80.3, 20.4, 15.2, 64.7), (170.2, 190.1, -59.9, -30.4)]
    coarse = np.asarray(regional_areas(grid(1), settings, boxes))
    fine = np.asarray(regional_areas(grid(2), settings, boxes))
    np.testing.assert_allclose(fine.reshape(2, 360, 2, 160, 2).sum(axis=(2, 4)), coarse, rtol=1e-12, atol=1e-3)
    expected = [
        settings.radius**2 * np.deg2rad(east - west) * (np.sin(np.deg2rad(north)) - np.sin(np.deg2rad(south)))
        for west, east, south, north in boxes
    ]
    np.testing.assert_allclose(coarse.sum(axis=(1, 2)), expected, rtol=1e-13)


def test_fixed_depth_observations_retain_constants_volumes_and_each_history_inventory():
    import jax.numpy as jnp
    from benchmarks.ad_demos.fixed_grid import depth_profiles

    old = jnp.array([[[0.0, 1.0, 2.0, 1.0], [1.0, 2.0, 1.0, 1.0]]])
    areas = jnp.array([[[2.0, 3.0]], [[0.0, 4.0]]])
    edges = jnp.array([0.0, 1.5, 3.0, 5.0])
    values = jnp.broadcast_to(jnp.array([10.0, 35.0, 2.0]), old.shape + (3,)) * (old > 0)[..., None]
    result = depth_profiles(values, old, areas, edges)
    np.testing.assert_allclose(result["profiles"], np.broadcast_to([10.0, 35.0, 2.0], (2, 3, 3)), atol=1e-13)
    expected_volume = np.array([[7.5, 7.5, 8.0], [6.0, 6.0, 8.0]])
    np.testing.assert_allclose(result["volume"], expected_volume, atol=1e-14)
    rng = np.random.default_rng(2710)
    values = jnp.asarray(rng.uniform(0.1, 2, old.shape + (3,)))
    result = depth_profiles(values, old, areas, edges)
    expected = np.einsum("rijk,ijkh->rh", areas[..., None] * old[None, ...], values)
    np.testing.assert_allclose(np.sum(result["inventory"], axis=1), expected, atol=1e-13)


def test_fixed_depth_objective_products_and_useful_coordinate_changes():
    import jax
    import jax.numpy as jnp
    from benchmarks.ad_demos.fixed_grid import depth_profiles, vertical_widths
    from veros.remapping import remap_cell_averages

    old = jnp.array([4.0, 3.0, 2.0, 1.0])
    values = jnp.array([[[2.0, 4.0, 7.0, 9.0]]])
    regions = jnp.ones((1, 1, 1))
    edges = jnp.array([0.0, 1.3, 4.2, 10.0])
    fixed_target = jnp.array([[8.0, 5.0, 3.0]])

    def function(coordinate):
        new = vertical_widths(old, coordinate)[None, None, :]
        remapped = remap_cell_averages(values, old[None, None, :], new, axis=2)
        profiles = depth_profiles(remapped, new, regions, edges)["profiles"]
        return jnp.sum((profiles - fixed_target) ** 2)

    point = jnp.asarray(0.2)
    tangent = jax.jvp(function, (point,), (jnp.asarray(1.0),))[1]
    gradient = jax.grad(function)(point)
    assert abs(float(tangent)) > 1e-4
    np.testing.assert_allclose(tangent, gradient, rtol=1e-10, atol=1e-11)
    for epsilon in (0.01, 0.003):
        difference = (function(point + epsilon) - function(point - epsilon)) / (2 * epsilon)
        np.testing.assert_allclose(tangent, difference, rtol=2e-3, atol=1e-8)
    for coordinate in (-0.25, 0.25):
        new = vertical_widths(old, coordinate)
        assert np.all(np.asarray(new) > 0)
        np.testing.assert_allclose(new.sum(), old.sum(), rtol=0, atol=1e-13)
        constant = depth_profiles(jnp.ones_like(values) * 7, new[None, None, :], regions, edges)
        np.testing.assert_allclose(constant["profiles"], 7, atol=1e-13)
