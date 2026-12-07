"""Compare EKE transport schemes on the same legacy step-18 state."""

import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import jax
import numpy as np
import scipy

from global_one_degree_energy_onset_v1 import FORCING_MD5, digest, record

REVISION = "8c0bdbb6162124a8649e7418fc9a4e2172c84e70"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("routing", choices=("on", "off"))
    parser.add_argument(
        "--steps", type=int, default=18, choices=(18,)
    )
    args = parser.parse_args()

    from veros import runtime_settings, veros_routine, variables as variable_module
    from veros.core import eke, tke
    from veros.setups.global_1deg import GlobalOneDegreeSetup
    from veros.state import VerosState
    from veros.tools.assets import ASSET_DIRECTORY

    use_jax = runtime_settings.backend == "jax"
    assert runtime_settings.float_type == "float64"
    if use_jax:
        assert jax.default_backend() == "cpu"
    asset = Path(ASSET_DIRECTORY) / "global_1deg" / "forcing_1deg_global.nc"
    assert hashlib.md5(asset.read_bytes()).hexdigest() == FORCING_MD5
    at_step_18 = {}
    focal_cell = (33, 86, 66)

    def capture(values):
        at_step_18.update(jax.tree.map(lambda x: np.asarray(x).item(), values))

    kernel_path = Path(eke.__file__)
    kernel = next(node for node in ast.parse(kernel_path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "integrate_eke_kernel")
    before_transport = next(i for i, node in enumerate(kernel.body) if isinstance(node, ast.If)
        and ast.unparse(node.test) == "settings.eke_transport_substeps")
    original = ast.dump(kernel)
    kernel.body[-1:-1] = ast.parse("""
def compare(_):
    repair_state = copy.copy(state)
    repair_state._settings = copy.copy(state.settings)
    with repair_state.settings.unlock():
        repair_state.settings.eke_transport_substeps = 1
    transported, cfl = transport_eke(repair_state, implicit_energy)

    def refine(_):
        with repair_state.settings.unlock():
            repair_state.settings.eke_transport_substeps = 8
        repaired, scaled_cfl = transport_eke(repair_state, implicit_energy)
        return repaired, scaled_cfl, npx.asarray(8)

    transported, transport_cfl, substeps = jax.lax.cond(
        cfl <= 1, lambda _: (transported, cfl, npx.asarray(1)), refine, None)
    owned = (slice(2, -2), slice(2, -2))
    thickness = vs.dzw.at[-1].multiply(0.5)
    volume = vs.area_t[owned][..., None] * thickness * water_mask
    donor = transported[owned]
    stock = vs.eke[owned][..., vs.taup1]
    incoming = implicit_energy[owned]
    jax.debug.callback(capture, dict(
        transported_at_legacy_argmin=donor[focal_cell],
        legacy_endpoint_at_argmin=stock[focal_cell],
        before_transport_at_argmin=incoming[focal_cell],
        before_transport_negative_cells=npx.count_nonzero(water_mask & (incoming < 0)),
        legacy_endpoint_negative_cells=npx.count_nonzero(water_mask & (stock < 0)),
        split_negative_cells=npx.count_nonzero(water_mask & (donor < 0)),
        split_nonfinite_cells=npx.count_nonzero(water_mask & ~npx.isfinite(donor)),
        split_relative_inventory_error=npx.sum((donor - incoming) * volume) / npx.sum(incoming * volume),
        transport_cfl=transport_cfl, substeps=substeps,
    ))
    return ()
jax.lax.cond(vs.itt == 17, compare, lambda _: (), None)
""").body
    kernel.body[before_transport:before_transport] = ast.parse("implicit_energy = vs.eke[..., vs.taup1]").body
    namespace = dict(vars(eke), jax=jax, copy=copy, capture=capture, focal_cell=focal_cell)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[kernel], type_ignores=[])),
        str(kernel_path), "exec"), namespace)
    eke.integrate_eke_kernel = namespace[kernel.name]
    del kernel.body[before_transport]
    del kernel.body[-3:-1]
    assert ast.dump(kernel) == original
    kernels = dict(eke=digest(kernel_path), tke=digest(Path(tke.__file__)))

    class DiagnosticReplay(GlobalOneDegreeSetup):
        @veros_routine
        def set_diagnostics(self, state):
            super().set_diagnostics(state)
            # Time-average arrays only feed diagnostic output and restart files.
            averages = state.diagnostics["averages"]
            averages.output_variables = []
            averages.sampling_frequency = None
            averages.output_frequency = None

    take_from_tke = args.routing == "on"
    original_initialize = VerosState.initialize_variables
    original_allocate = variable_module.allocate
    init_stats = dict(requested=0, unique=0)

    def initialize_shared_fills(state):
        fills = {}

        def allocate(dimensions, grid, dtype=None, *, fill=0):
            key = (
                variable_module.get_shape(dimensions, grid),
                dtype or runtime_settings.float_type,
                fill,
            )
            init_stats["requested"] += 1
            if key not in fills:
                value = original_allocate(dimensions, grid, dtype=dtype, fill=fill)
                fills[key] = value.block_until_ready() if use_jax else value
                init_stats["unique"] += 1
            return fills[key]

        with patch.object(variable_module, "allocate", allocate):
            original_initialize(state)

    report = dict(
        status="setup",
        revision=REVISION,
        forcing_md5=FORCING_MD5,
        forcing_sha256=digest(asset),
        producer_sha256=digest(Path(__file__)),
        record_source_sha256=digest(
            Path(__file__).with_name("global_one_degree_energy_onset_v1.py")
        ),
        original_kernel_sha256=kernels,
        backend=runtime_settings.backend,
        time_averaging_disabled=True,
        shared_immutable_initial_fills=init_stats,
        jax=jax.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        enable_take_P_diss_adv_from_tke=take_from_tke,
        steps=[],
        AD_calls=0,
    )
    record(args.destination, report)
    setup = DiagnosticReplay(override={
        "enable_take_P_diss_adv_from_tke": take_from_tke,
        "enable_idemix": False,
        "enable_tke_zero_floor": False,
        "enable_eke_zero_floor": False,
        "eke_transport_substeps": 0,
        "enable_eke_superbee_advection": True,
        "enable_tke_superbee_advection": True,
        "kappaH_min": 2e-5,
        "enable_kappaH_profile": True,
        "enable_idemix_hor_diffusion_iter": False,
        "enable_idemix_superbee_advection": True,
        "enable_idemix_hor_diffusion": True,
    })
    with patch.object(VerosState, "initialize_variables", initialize_shared_fills):
        setup.setup()
    state = setup.state
    assert state.settings.dt_mom == state.settings.dt_tracer == 1800
    assert not state.settings.enable_idemix and state.settings.eke_transport_substeps == 0
    assert tuple(state.dimensions[key] for key in ("xt", "yt", "zt")) == (360, 160, 115)
    assert state.settings.enable_take_P_diss_adv_from_tke == take_from_tke
    cfg = dict(state.settings.items())
    cfg.pop("enable_take_P_diss_adv_from_tke")
    report.update(
        status="in_progress",
        matched_settings_sha256=hashlib.sha256(
            json.dumps(cfg, sort_keys=True).encode()
        ).hexdigest(),
    )
    record(args.destination, report)
    variables = state.variables
    wet = np.asarray(variables.maskW[2:-2, 2:-2])
    report["wet_mask_sha256"] = hashlib.sha256(wet.tobytes()).hexdigest()
    for i in range(1, args.steps + 1):
        began = time.monotonic()
        setup.step(state)
        jax.effects_barrier()
        report["steps"].append(dict(step=i, seconds=time.monotonic() - began))
        record(args.destination, report)
        print(i, flush=True)
    reference = json.loads(args.destination.with_name("global-one-degree-routing-v3-decision.json").read_text())
    reference = reference["lanes"][args.routing]["first_negative_eke_endpoint"]
    report["step_18_comparison"] = at_step_18
    record(args.destination, report)
    np.testing.assert_allclose(at_step_18["legacy_endpoint_at_argmin"], reference["final_minimum"], rtol=2e-12)
    np.testing.assert_allclose(at_step_18["before_transport_at_argmin"], reference["argmin_stage_values"][2], rtol=2e-12)
    assert at_step_18["before_transport_negative_cells"] == 0
    assert at_step_18["legacy_endpoint_negative_cells"] == 1
    assert at_step_18["split_nonfinite_cells"] == at_step_18["split_negative_cells"] == 0
    assert abs(at_step_18["split_relative_inventory_error"]) < 1e-12
    assert at_step_18["transported_at_legacy_argmin"] >= 0
    report["status"] = "completed_matched_horizon"
    record(args.destination, report)


if __name__ == "__main__":
    main()
