import numpy as np
import pytest

from veros import runtime_settings
from veros.core import eke
from veros.diagnostics.energy import Energy, diagnose_kernel
from veros.state import get_default_state


@pytest.mark.parametrize("substeps", (1, 3))
@pytest.mark.parametrize("cyclic", (False, True))
def test_eke_transport_matches_owned_face_inventory(substeps, cyclic):
    state = get_default_state()
    with state.settings.unlock():
        state.settings.update(
            nx=3, ny=2, nz=3, dt_tracer=2, enable_eke=True, eke_transport_substeps=substeps, enable_cyclic_x=cyclic
        )
    state.initialize_variables()
    vs = state.variables
    shape = vs.maskW.shape
    wet = np.zeros(shape, dtype=bool)
    wet[2:-2, 2:-2] = True
    wet[2, 2, 0] = False
    rng = np.random.default_rng(42)
    energy = rng.uniform(0, 1, shape) * wet
    energy[3, 2, 1] = 0
    u, v, w = rng.uniform(-0.2, 0.2, (3, *shape))
    kgm = rng.uniform(0, 700, shape)
    owned = (slice(2, -2), slice(2, -2))
    if cyclic:
        for field in (wet, u, v, w, kgm):
            field[:2], field[-2:] = field[-4:-2], field[2:4]
    dx, dy = 90.0, 120.0
    width = np.array([3.0, 5.0, 8.0])
    occupied = width.copy()
    occupied[-1] *= 0.5
    volume = dx * dy * occupied
    with vs.unlock():
        vs.maskW = wet
        vs.u_wgrid, vs.v_wgrid, vs.w_wgrid = u, v, w
        vs.K_gm = kgm
        vs.area_t = np.full(vs.area_t.shape, dx * dy)
        vs.dxt = vs.dxu = np.full(vs.dxt.shape, dx)
        vs.dyt = vs.dyu = np.full(vs.dyt.shape, dy)
        vs.cost = vs.cosu = np.ones(vs.cost.shape)
        vs.dzw = width

    def exchange(tendency, left, right, velocity_transport, diffusive_conductance):
        if wet[left] and wet[right]:
            specific_energy = expected[left] if velocity_transport > 0 else expected[right]
            rate = velocity_transport * specific_energy + diffusive_conductance * (expected[left] - expected[right])
            tendency[left] -= rate / volume[left[-1]]
            tendency[right] += rate / volume[right[-1]]

    expected = energy.copy()
    for _ in range(substeps):
        tendency = np.zeros_like(energy)
        for x, y, k in np.argwhere(wet[owned]):
            i, j = x + 2, y + 2
            left = (i, j, k)
            if i + 1 < shape[0] - 2 or cyclic:
                right = (2 + (x + 1) % state.settings.nx, j, k)
                diffusivity = max(250, (kgm[left] + kgm[right]) / 2)
                exchange(tendency, left, right, u[left] * dy * width[k], diffusivity * dy * occupied[k] / dx)
            if j + 1 < shape[1] - 2:
                right = (i, j + 1, k)
                diffusivity = max(250, (kgm[left] + kgm[right]) / 2)
                exchange(tendency, left, right, v[left] * dx * width[k], diffusivity * dx * occupied[k] / dy)
            if k + 1 < shape[2]:
                exchange(tendency, left, (i, j, k + 1), w[left] * dx * dy, 0)
        expected += (state.settings.dt_tracer / substeps) * tendency

    from veros import runtime_state

    actual, cfl = eke.transport_eke(state, runtime_state.backend_module.asarray(energy))
    actual = np.asarray(actual)[owned]
    assert 0 < cfl < 1
    np.testing.assert_allclose(actual, expected[owned], rtol=2e-15, atol=1e-15)
    np.testing.assert_allclose(np.sum(actual * volume), np.sum(energy[owned] * volume), rtol=2e-15)
    assert np.min(actual) >= 0
    assert actual[1, 0, 1] > 0

    if runtime_settings.backend == "jax":
        import jax
        import jax.numpy as jnp

        volumes = jnp.asarray(wet[owned] * volume)
        gradient = jax.grad(lambda q: jnp.sum(eke.transport_eke(state, q)[0][owned] * volumes))(jnp.asarray(energy))
        np.testing.assert_allclose(gradient, jnp.zeros_like(gradient).at[owned].set(volumes), rtol=2e-15, atol=1e-13)


def test_split_eke_floor_is_diagnosed_and_excess_outflow_fails():
    state = get_default_state()
    with state.settings.unlock():
        state.settings.update(
            nx=2, ny=2, nz=2, dt_tracer=2, enable_eke=True, eke_transport_substeps=1, enable_eke_zero_floor=True
        )
    state.initialize_variables()
    vs = state.variables
    owned = (slice(2, -2), slice(2, -2))
    wet = np.zeros(vs.maskW.shape, dtype=bool)
    wet[owned] = True
    rate = 1e-6
    with vs.unlock():
        vs.maskW = wet
        vs.kbot = wet[..., 0].astype(np.int32)
        vs.P_diss_iso = rate * wet
        vs.eke_len = np.ones(wet.shape)
        vs.area_t = np.full(vs.area_t.shape, 1e4)
        vs.dxt = vs.dxu = np.full(vs.dxt.shape, 100.0)
        vs.dyt = vs.dyu = np.full(vs.dyt.shape, 100.0)
        vs.cost = vs.cosu = np.ones(vs.cost.shape)
        vs.dzw = vs.dzt = np.array([3.0, 4.0])

    eke.integrate_eke(state)
    assert 0 < float(vs.eke_transport_cfl) < 1
    np.testing.assert_array_equal(np.asarray(vs.eke[owned])[..., int(vs.taup1)], 0)
    np.testing.assert_allclose(vs.eke_floor_work[owned], rate, rtol=1e-15)
    energy = Energy(state)
    energy.initialize_variables(state)
    energy.diagnose(state)
    volume = 4 * 1e4 * (3 + 0.5 * 4)
    np.testing.assert_allclose(energy.variables.eke_floor_work_m, rate * volume, rtol=1e-15)
    np.testing.assert_allclose(diagnose_kernel(state).deke_m, 0)

    with vs.unlock():
        vs.u_wgrid = 100.0 * wet
    with pytest.raises(RuntimeError, match="Increase eke_transport_substeps"):
        eke.integrate_eke(state)
