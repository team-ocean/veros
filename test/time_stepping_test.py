import numpy as np

from veros import veros_routine
from veros.setups.acc import ACCSetup


class MomentumTimestepSetup(ACCSetup):
    @veros_routine
    def set_diagnostics(self, state):
        state.diagnostics.clear()


def test_asynchronous_timestep_scales_momentum_increment():
    def run_one_step(dt_mom):
        simulation = MomentumTimestepSetup(
            override=dict(
                nx=8,
                ny=8,
                dt_mom=dt_mom,
                dt_tracer=6.0,
                runlen=6.0,
            )
        )
        simulation.setup()

        vs = simulation.state.variables
        initial_u = np.asarray(vs.u[..., vs.tau]).copy()
        simulation.step(simulation.state)
        return np.asarray(vs.u[..., vs.tau]) - initial_u, float(vs.time)

    short_step, short_time = run_one_step(2.0)
    long_step, long_time = run_one_step(4.0)

    # Momentum advances by dt_mom once per tracer iteration, while the clock
    # advances by dt_tracer. This is the intended asynchronous stepping mode.
    np.testing.assert_allclose(long_step, 2.0 * short_step, rtol=1e-12, atol=1e-14)
    assert short_time == long_time == 6.0
