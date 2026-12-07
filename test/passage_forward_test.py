"""Exact rest requires initial profiles compatible with the prescribed mixing."""

import numpy as np
import pytest


@pytest.mark.parametrize("diffusivity,uniform", ((0, False), (1e-4, True)))
def test_zero_flux_passage_controls_remain_at_rest(diffusivity, uniform):
    from veros import runtime_settings

    if runtime_settings.backend != "numpy":
        pytest.skip("ordinary SciPy whole-cell control")
    object.__setattr__(runtime_settings, "diskless_mode", True)
    object.__setattr__(runtime_settings, "linear_solver", "scipy")
    from benchmarks.ad_demos.passage_rest_diagnosis import control

    model = control(diffusivity=diffusivity, uniform=uniform)
    vs = model.state.variables
    initial = np.asarray(vs.temp[..., int(vs.tau)]).copy()
    for _ in range(8):
        model.step(model.state)
    np.testing.assert_allclose(vs.temp[..., int(vs.tau)], initial, rtol=0, atol=1e-12)
    for name in ("u", "v", "w"):
        np.testing.assert_allclose(getattr(vs, name), 0, rtol=0, atol=1e-12)
