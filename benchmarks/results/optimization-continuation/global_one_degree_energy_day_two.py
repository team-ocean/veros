"""Measure the EKE transport limit in the repaired one-degree setup through day two."""

import argparse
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
        "--steps", type=int, default=96, choices=range(1, 97), metavar="1–96"
    )
    parser.add_argument("--eke-substeps", type=int, default=1, choices=(1, 2))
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
    kernels = {kind: digest(Path(module.__file__)) for kind, module in (("tke", tke), ("eke", eke))}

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
        implementation_sha256={
            str(path.relative_to(Path(eke.__file__).parents[2])): digest(path)
            for path in sorted(Path(eke.__file__).parents[1].rglob("*.py"))
        },
        shared_immutable_initial_fills=init_stats,
        jax=jax.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        enable_take_P_diss_adv_from_tke=take_from_tke,
        steps=[],
        AD_calls=0,
    )
    record(args.destination, report)
    setup = DiagnosticReplay(
        override={
            "enable_take_P_diss_adv_from_tke": take_from_tke,
            "eke_transport_substeps": args.eke_substeps,
        }
    )
    with patch.object(VerosState, "initialize_variables", initialize_shared_fills):
        setup.setup()
    state = setup.state
    assert state.settings.dt_mom == state.settings.dt_tracer == 1800
    assert state.settings.enable_idemix and state.settings.enable_tke_zero_floor
    assert state.settings.eke_transport_substeps > 0
    assert state.settings.enable_eke_zero_floor
    assert tuple(state.dimensions[key] for key in ("xt", "yt", "zt")) == (360, 160, 115)
    assert state.settings.enable_take_P_diss_adv_from_tke == take_from_tke
    cfg = dict(state.settings.items())
    cfg.pop("enable_take_P_diss_adv_from_tke")
    report.update(
        status="in_progress",
        settings=cfg,
        matched_settings_sha256=hashlib.sha256(
            json.dumps(cfg, sort_keys=True).encode()
        ).hexdigest(),
    )
    record(args.destination, report)
    variables = state.variables
    import jax.numpy as jnp
    wet = np.asarray(variables.maskW[2:-2, 2:-2])
    volume = jnp.asarray(wet) * variables.area_t[2:-2, 2:-2, None] * variables.dzw.at[-1].multiply(0.5)

    @jax.jit
    def endpoint(vs):
        def field(name, slot=None):
            value = getattr(vs, name)[2:-2, 2:-2]
            return value if slot is None else value[..., slot]

        def stats(name):
            value = field(name, vs.tau)
            wet = volume > 0
            return dict(
                negatives=jnp.count_nonzero(wet & (value < 0)),
                nonfinite=jnp.count_nonzero(wet & ~jnp.isfinite(value)),
                minimum=jnp.min(jnp.where(wet, value, jnp.inf)),
                maximum=jnp.max(jnp.where(wet, value, -jnp.inf)),
                integral=jnp.sum(volume * value),
            )

        return dict(
            tke=stats("tke"), eke=stats("eke"), wave=stats("E_iw"),
            wave_dissipation_integral=jnp.sum(volume * field("iw_diss")),
            tke_floor_integral=jnp.sum(volume * field("tke_floor_work")),
            eke_floor_integral=jnp.sum(volume * field("eke_floor_work")),
            eke_floor_max=jnp.max(field("eke_floor_work")),
            eke_floor_cells=jnp.count_nonzero(field("eke_floor_work")),
            eke_transport_cfl=vs.eke_transport_cfl,
            tke_floor_max=jnp.max(field("tke_floor_work")),
            tke_floor_cells=jnp.count_nonzero(field("tke_floor_work")),
            tke_surface_integral=jnp.sum(vs.area_t[2:-2, 2:-2] * field("tke_surf_corr")),
            zonal_velocity_max=jnp.max(jnp.abs(field("u", vs.tau))),
            meridional_velocity_max=jnp.max(jnp.abs(field("v", vs.tau))),
            temperature_max=jnp.max(jnp.abs(field("temp", vs.tau))),
            salinity_max=jnp.max(jnp.abs(field("salt", vs.tau))),
        )
    report["wet_mask_sha256"] = hashlib.sha256(wet.tobytes()).hexdigest()
    for i in range(1, args.steps + 1):
        began = time.monotonic()
        try:
            setup.step(state)
        except RuntimeError as err:
            if not str(err).startswith("EKE transport CFL is "):
                raise
            report.update(status="eke_cfl_limit", first_rejected_step=i, message=str(err))
            if args.eke_substeps == 1:
                # The routine checks CFL before updating any EKE outputs. Momentum,
                # thermodynamics and W-grid velocities remain available at this stage.
                with state.settings.unlock():
                    state.settings.eke_transport_substeps = 2
                candidate = eke.integrate_eke_kernel(state)
                owned = candidate.eke[2:-2, 2:-2, :, int(variables.taup1)]
                report["same_state_two_substeps"] = dict(
                    cfl=float(candidate.eke_transport_cfl),
                    negative_wet_cells=int(jnp.count_nonzero(wet & (owned < 0))),
                    nonfinite_wet_cells=int(jnp.count_nonzero(wet & ~jnp.isfinite(owned))),
                )
            record(args.destination, report)
            return
        row = jax.tree.map(lambda x: np.asarray(x).item(), endpoint(variables))
        row.update(step=i, seconds=time.monotonic() - began)
        report["steps"].append(row)
        record(args.destination, report)
        print(i, [row[k]["negatives"] for k in ("tke", "eke", "wave")], row["seconds"], flush=True)
        for k in ("tke", "eke", "wave"):
            assert row[k]["nonfinite"] == row[k]["negatives"] == 0, (i, k, row[k])
        assert all(np.isfinite(row[key]) for key in ("zonal_velocity_max", "meridional_velocity_max",
            "temperature_max", "salinity_max")), row
    report["status"] = "completed_matched_horizon"
    record(args.destination, report)


if __name__ == "__main__":
    main()
