"""The passage must connect native wet faces and measure counterflow."""

import numpy as np
import pytest

from benchmarks.ad_demos.passage import (
    GAP, LAYER_M, NZ, RIDGE, WIDTH_M, exchange_components, geometry, section_area, surface_components,
)


@pytest.mark.parametrize("depth", (0, 100, 175, 225, 300))
def test_native_passage_depth_connectivity_volume_and_face_area(depth):
    state = geometry(depth)
    vs = state.variables
    assert surface_components(state) == (1 if depth else 2)
    np.testing.assert_allclose(vs.ht[RIDGE + 2, GAP.start + 2 : GAP.stop + 2], depth, atol=1e-12)
    expected = (GAP.stop - GAP.start) * WIDTH_M * depth
    np.testing.assert_allclose(np.sum(section_area(state)), expected, rtol=1e-14, atol=1e-10)
    np.testing.assert_array_equal(section_area(state), section_area(state, downstream=True))
    volume = np.sum(vs.area_t[2:-2, 2:-2, None] * vs.hfacT[2:-2, 2:-2] * vs.dzt)
    base = (state.settings.nx - 1) * state.settings.ny * WIDTH_M**2 * NZ * LAYER_M
    np.testing.assert_allclose(volume - base, (GAP.stop - GAP.start) * WIDTH_M**2 * depth, rtol=1e-14, atol=1e-3)
    assert np.all(vs.Nsqr[..., int(vs.tau)][vs.maskW] > 0)
    for layer in range(NZ):
        values = vs.rho[:, :, layer, int(vs.tau)][vs.maskT[:, :, layer]]
        assert np.ptp(values) == 0


@pytest.mark.parametrize("depth,realized_depth", ((0, 0), (100, 100), (175, 150), (225, 200), (300, 300)))
def test_realization_matches_an_independent_whole_cell_geometry(depth, realized_depth):
    realized, independent = geometry(depth, realized=True), geometry(realized_depth)
    for name in ("kbot", "maskT", "maskU", "maskV", "hfacT", "hfacU", "hfacV", "ht", "hu", "hv"):
        np.testing.assert_array_equal(getattr(realized.variables, name), getattr(independent.variables, name))
    np.testing.assert_array_equal(
        np.asarray(realized.variables.hfacT), np.asarray(realized.variables.maskT, dtype=float)
    )


@pytest.mark.parametrize("depth", (-1, 301, float("nan"), 1, 51))
def test_invalid_or_unresolved_bottom_cells_are_rejected(depth):
    with pytest.raises(ValueError):
        geometry(depth)


def test_counterflow_survives_zero_net_transport_and_orientation_reversal():
    state = geometry(300)
    area = np.asarray(section_area(state))
    velocity = np.zeros_like(area)
    velocity[:, -3:] = 0.1
    velocity[:, -6:-3] = -0.1
    flow = exchange_components(velocity, area)
    assert flow["net"] == 0
    np.testing.assert_allclose(flow["paired_exchange"], 600_000)
    reversed_flow = exchange_components(-velocity, area)
    assert reversed_flow["eastward"] == flow["westward"]
    assert reversed_flow["westward"] == flow["eastward"]
    assert reversed_flow["paired_exchange"] == flow["paired_exchange"]
    assert exchange_components(abs(velocity), area)["paired_exchange"] == 0
    assert exchange_components(velocity * 0, area)["paired_exchange"] == 0
    assert all(value == 0 for value in exchange_components(velocity, area * 0).values())
