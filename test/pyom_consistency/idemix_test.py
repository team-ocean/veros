import pytest

from veros.core import idemix
from veros.pyom_compat import get_random_state

from test_base import compare_state


TEST_SETTINGS = dict(
    nx=70,
    ny=60,
    nz=50,
    dt_tracer=3600,
    dt_mom=3600,
    enable_idemix=True,
    enable_idemix_hor_diffusion=True,
    enable_idemix_superbee_advection=True,
    enable_eke=True,
    enable_store_cabbeling_heat=True,
    enable_eke_diss_bottom=True,
    enable_eke_diss_surfbot=True,
    enable_store_bottom_friction_tke=True,
    enable_TEM_friction=True,
)

PROBLEM_SETS = {
    "eke": dict(enable_eke=True),
    "no-eke": dict(enable_eke=False),
    "no-gm-or-friction-transfer": dict(
        enable_eke=False,
        enable_store_lateral_friction_heat=True,
        enable_store_gm_diss_in_idemix=False,
    ),
    "no-eke_diss_bottom": dict(enable_eke_diss_bottom=False),
    "no-eke_diss_surfbot": dict(enable_eke_diss_surfbot=False),
    "substepped-dst3": dict(
        enable_idemix_hor_diffusion=False,
        enable_idemix_hor_diffusion_iter=True,
        idemix_hor_diffusion_iter=3,
        enable_idemix_superbee_advection=False,
        enable_idemix_dst3_advection=True,
        enable_idemix_AB_time_stepping=False,
        enable_cyclic_x=True,
    ),
}


@pytest.mark.parametrize("substeps", [1, 3])
def test_set_idemix_parameter(pyom2_lib, substeps):
    settings = {
        **TEST_SETTINGS,
        "enable_idemix_hor_diffusion": substeps == 1,
        "enable_idemix_hor_diffusion_iter": substeps > 1,
        "idemix_hor_diffusion_iter": substeps,
    }
    vs_state, pyom_obj = get_random_state(pyom2_lib, extra_settings=settings)
    vs_state.variables.update(idemix.set_idemix_parameter(vs_state))
    pyom_obj.set_idemix_parameter()
    compare_state(vs_state, pyom_obj)


@pytest.mark.parametrize("problem_set", PROBLEM_SETS)
def test_integrate_idemix(pyom2_lib, problem_set):
    settings = {**TEST_SETTINGS, **PROBLEM_SETS[problem_set]}
    vs_state, pyom_obj = get_random_state(pyom2_lib, extra_settings=settings)

    vs_state.variables.update(idemix.integrate_idemix(vs_state))
    pyom_obj.integrate_idemix()
    compare_state(vs_state, pyom_obj)
