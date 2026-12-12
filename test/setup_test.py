import pytest


@pytest.fixture(autouse=True)
def set_options():
    from veros import runtime_settings

    object.__setattr__(runtime_settings, "diskless_mode", True)
    try:
        yield
    finally:
        object.__setattr__(runtime_settings, "diskless_mode", False)


@pytest.mark.parametrize("float_type", ("float32", "float64"))
def test_setup_acc(float_type):
    from veros import runtime_settings

    object.__setattr__(runtime_settings, "float_type", float_type)

    from veros.setups.acc import ACCSetup

    sim = ACCSetup()
    sim.setup()

    with sim.state.settings.unlock():
        sim.state.settings.runlen = sim.state.settings.dt_tracer * 20

    sim.run()


def test_setup_acc_basic():
    from veros.setups.acc_basic import ACCBasicSetup

    sim = ACCBasicSetup()
    sim.setup()

    with sim.state.settings.unlock():
        sim.state.settings.runlen = sim.state.settings.dt_tracer * 20

    sim.run()


def test_setup_4deg():
    from veros.setups.global_4deg import GlobalFourDegreeSetup

    sim = GlobalFourDegreeSetup()
    sim.setup()

    with sim.state.settings.unlock():
        sim.state.settings.runlen = sim.state.settings.dt_tracer * 20

    sim.run()


def test_setup_flexible():
    from veros.setups.global_flexible import GlobalFlexibleResolutionSetup

    sim = GlobalFlexibleResolutionSetup(
        override=dict(
            nx=100,
            ny=50,
            dt_tracer=3600,
            dt_mom=3600,
        )
    )
    sim.setup()

    with sim.state.settings.unlock():
        sim.state.settings.runlen = sim.state.settings.dt_tracer * 20

    sim.run()


def test_setup_flexible_idemix():
    import numpy as np

    from veros.setups.global_flexible import GlobalFlexibleResolutionSetup
    from veros.tools import interpolate

    sim = GlobalFlexibleResolutionSetup(override=dict(nx=100, ny=50, enable_idemix=True))
    sim.setup()
    state = sim.state
    vs = state.variables
    owned = (slice(2, -2), slice(2, -2))
    wet_columns = np.asarray(vs.maskW[owned][..., -1])

    for forcing in (vs.forc_iw_bottom, vs.forc_iw_surface):
        interior = np.asarray(forcing[owned])
        assert np.all(np.isfinite(interior))
        assert np.all(interior >= 0)
        assert not np.any(interior[~wet_columns])
        assert np.any(interior[wet_columns] > 0)

    forcing_grid = tuple(sim._get_data(axis) for axis in ("xt", "yt"))
    model_grid = (vs.xt[2:-2], vs.yt[2:-2])
    area = np.asarray(vs.area_t[owned])
    for flux, name, fraction in (
        (vs.forc_iw_bottom, "tidal_energy", 1.0),
        (vs.forc_iw_surface, "wind_energy", 0.2),
    ):
        interpolated = np.asarray(interpolate(forcing_grid, sim._get_data(name), model_grid))
        expected_power = fraction * np.sum(interpolated * area * wet_columns)
        actual_power = np.sum(np.asarray(flux[owned]) * area) * state.settings.rho_0
        np.testing.assert_allclose(actual_power, expected_power, rtol=2e-6)

    sim.step(state)
    assert np.any(np.asarray(vs.E_iw[owned][..., vs.tau]) > 0)


def test_setup_1deg():
    from veros.setups.global_1deg import GlobalOneDegreeSetup

    # too big to test
    GlobalOneDegreeSetup()


def test_setup_north_atlantic():
    from veros.setups.north_atlantic import NorthAtlanticSetup

    sim = NorthAtlanticSetup(override=dict(nx=100, ny=100, nz=50))
    sim.setup()

    with sim.state.settings.unlock():
        sim.state.settings.runlen = sim.state.settings.dt_tracer

    sim.run()


def test_setup_idemix_parameters():
    import numpy as np

    from veros.core import idemix
    from veros.setups.acc_basic import ACCBasicSetup

    sim = ACCBasicSetup(override=dict(nx=12, ny=12, enable_idemix=True))
    sim.setup()
    expected = idemix.set_idemix_parameter(sim.state)

    assert np.any(expected.c0 > 0)
    assert np.any(expected.v0 > 0)
    assert np.any(expected.alpha_c > 0)

    sim.step(sim.state)

    for name, value in expected._asdict().items():
        np.testing.assert_allclose(sim.state.variables.get(name), value)
