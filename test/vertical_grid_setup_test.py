import numpy as np
import pytest


def calculate_grid(widths):
    from veros.core.numerics import calc_grid
    from veros.core.operators import numpy as npx
    from veros.state import get_default_state

    state = get_default_state()
    with state.settings.unlock():
        state.settings.nx = state.settings.ny = 4
        state.settings.nz = len(widths)
        state.settings.coord_degree = False
    state.initialize_variables()
    with state.variables.unlock():
        state.variables.dxt = npx.full_like(state.variables.dxt, 2500)
        state.variables.dyt = npx.full_like(state.variables.dyt, 5000)
        state.variables.dzt = npx.asarray(widths, dtype=state.variables.dzt.dtype)
        calc_grid(state)
    return state.variables


def test_positive_layer_widths_can_produce_nonpositive_center_spacing():
    widths = (25,) * 25 + (20, 5) + (25,) * 6
    with pytest.raises(ValueError, match=r"spacings \(dzw\) must be finite and positive"):
        calculate_grid(widths)


@pytest.mark.parametrize("widths", [(5,) * 160, (35, 30, 25, 20)])
def test_valid_vertical_grids_are_initialized(widths):
    variables = calculate_grid(widths)
    assert np.all(np.asarray(variables.dzw) > 0)
    assert variables.zw[-1] == 0
    assert variables.zw[0] - variables.dzt[0] == -sum(widths)
