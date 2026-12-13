import os

import h5py
import numpy as np
import pytest

from veros import veros_routine
from veros.setups.acc import ACCSetup


def _normalize(*arrays):
    if any(a.size == 0 for a in arrays):
        return arrays

    norm = np.abs(arrays[0]).max()
    if norm == 0.0:
        return arrays

    return (a / norm for a in arrays)


class RestartSetup(ACCSetup):
    @veros_routine
    def set_diagnostics(self, state):
        for diag in state.diagnostics.values():
            diag.sampling_frequency = state.settings.dt_tracer
            diag.output_frequency = None


@pytest.mark.parametrize("energy_floors", (False, True))
def test_restart(tmpdir, energy_floors):
    os.chdir(tmpdir)

    timesteps_1 = 5
    timesteps_2 = 5

    dt_tracer = 1800 if energy_floors else 86_400 / 2
    restart_file = "restart.h5"
    energy_settings = dict(
        enable_tke_zero_floor=energy_floors,
        enable_external_background_mixing_work=energy_floors,
    )
    if energy_floors:
        energy_settings.update(
            enable_eke=True,
            enable_eke_superbee_advection=False,
            eke_transport_substeps=1,
            enable_eke_zero_floor=True,
            enable_tke=True,
            enable_idemix=True,
        )

    acc_no_restart = RestartSetup(
        override=dict(
            identifier="ACC_no_restart",
            restart_input_filename=None,
            restart_output_filename=restart_file,
            dt_tracer=dt_tracer,
            runlen=timesteps_1 * dt_tracer,
            **energy_settings,
        )
    )
    acc_no_restart.setup()
    acc_no_restart.run()

    acc_restart = RestartSetup(
        override=dict(
            identifier="ACC_restart",
            restart_input_filename=restart_file,
            restart_output_filename=None,
            dt_tracer=dt_tracer,
            runlen=timesteps_2 * dt_tracer,
            **energy_settings,
        )
    )
    acc_restart.setup()
    acc_restart.run()

    with acc_no_restart.state.settings.unlock():
        acc_no_restart.state.settings.runlen = timesteps_2 * dt_tracer

    acc_no_restart.run()

    state_1, state_2 = acc_restart.state, acc_no_restart.state

    for setting in state_1.settings.fields():
        if setting in ("identifier", "restart_input_filename", "restart_output_filename", "runlen"):
            continue

        s1 = state_1.settings.get(setting)
        s2 = state_2.settings.get(setting)
        assert s1 == s2

    def check_var(var):
        v1 = state_1.variables.get(var)
        v2 = state_2.variables.get(var)
        np.testing.assert_allclose(*_normalize(v1, v2), atol=1e-10, rtol=0)

    for var in state_1.variables.fields():
        if var in ("itt",):
            continue

        # salt is not used by this setup, contains only numerical noise
        if "salt" in var:
            continue

        check_var(var)

    def check_diag_var(diag, var):
        v1 = state_1.diagnostics[diag].variables.get(var)
        v2 = state_2.diagnostics[diag].variables.get(var)
        np.testing.assert_allclose(*_normalize(v1, v2), atol=1e-10, rtol=0)

    for diag in state_1.diagnostics:
        if getattr(state_1.diagnostics[diag], "variables", None) is None:
            continue

        for var in state_1.diagnostics[diag].variables.fields():
            if var in ("itt",):
                continue

            check_diag_var(diag, var)

    if energy_floors:
        added_accumulators = ("tke_floor_work_m", "eke_floor_work_m", "background_mixing_work_m")
        with h5py.File(restart_file, "r+") as checkpoint:
            for name in added_accumulators:
                del checkpoint["energy"][name]

        old_restart = RestartSetup(
            override=dict(
                identifier="ACC_old_restart",
                restart_input_filename=restart_file,
                dt_tracer=dt_tracer,
                **energy_settings,
            )
        )
        old_restart.setup()
        for name in added_accumulators:
            assert old_restart.state.diagnostics["energy"].variables.get(name) == 0
