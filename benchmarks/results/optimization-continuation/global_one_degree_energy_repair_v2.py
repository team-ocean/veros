"""Trace energy stages in the repaired 1-degree setup."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import jax
import numpy as np
import scipy

from global_one_degree_energy_onset_v1 import FORCING_MD5, digest, observe_stage, record

REVISION = "8c0bdbb6162124a8649e7418fc9a4e2172c84e70"


def instrument(module, field, callback, use_jax):
    path = Path(module.__file__)
    name = f"integrate_{field}_kernel"
    function = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    original = ast.dump(function)
    before_advection = next(
        i
        for i, node in enumerate(function.body)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == f"settings.enable_{field}_dst3_advection"
    )
    fields = {
        "tke": (
            "K_diss_v",
            "K_diss_bot",
            "P_diss_v",
            "P_diss_adv",
            "P_diss_nonlin",
            "eke_diss_tke",
            "eke_diss_iw",
        ),
        "eke": ("K_diss_gm", "K_diss_h", "P_diss_skew", "P_diss_hmix", "P_diss_iso"),
    }[field]
    dt = "dt_tke" if field == "tke" else "settings.dt_tracer"
    sources = ", ".join(f"{key!r}: {dt} * vs.{key}[2:-2, 2:-2]" for key in fields)
    assert isinstance(function.body[-1], ast.Return)
    observer = "jax.debug.callback(record_stage, " if use_jax else "record_stage("
    observation = ast.parse(f"""
{observer}vs.itt, observe_stage(
    {field!r}, water_mask, vs.{field}[2:-2, 2:-2, :, vs.tau], d_tri, sol,
    pre_advection, vs.{field}[2:-2, 2:-2, :, vs.taup1], {{{sources}}}, npx))
""").body
    snapshot = ast.parse(f"pre_advection = vs.{field}[2:-2, 2:-2, :, vs.taup1]").body
    if field == "eke":
        branch = next(node for node in function.body if isinstance(node, ast.If)
            and ast.unparse(node.test) == "settings.eke_transport_substeps")
        branch.body[:0] = snapshot
        branch.body[-1:-1] = observation
    else:
        function.body[-1:-1] = observation
        function.body[before_advection:before_advection] = snapshot
    namespace = dict(
        vars(module), jax=jax, observe_stage=observe_stage, record_stage=callback
    )
    tree = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(tree, str(path), "exec"), namespace)
    if field == "eke":
        del branch.body[0]
        del branch.body[-2]
    else:
        del function.body[before_advection]
        del function.body[-2]
    assert ast.dump(function) == original
    setattr(module, name, namespace[name])
    return digest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("routing", choices=("on", "off"))
    parser.add_argument(
        "--steps", type=int, default=48, choices=range(1, 49), metavar="1–48"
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
    callbacks = {"tke": {}, "eke": {}}

    def receive(kind):
        def save(iteration, row):
            callbacks[kind][int(iteration) + 1] = jax.tree.map(
                lambda x: np.asarray(x).item(), row
            )

        return save

    kernels = {
        kind: instrument(module, kind, receive(kind), use_jax)
        for kind, module in (("tke", tke), ("eke", eke))
    }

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
    setup = DiagnosticReplay(
        override={"enable_take_P_diss_adv_from_tke": take_from_tke, "enable_store_cabbeling_heat": True}
    )
    with patch.object(VerosState, "initialize_variables", initialize_shared_fills):
        setup.setup()
    state = setup.state
    assert state.settings.dt_mom == state.settings.dt_tracer == 1800
    assert state.settings.enable_idemix and state.settings.enable_tke_zero_floor
    assert state.settings.eke_transport_substeps > 0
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
        if use_jax:
            jax.effects_barrier()
        row = dict(step=i, seconds=time.monotonic() - began)
        for kind in ("tke", "eke"):
            metrics = callbacks[kind].pop(i)
            values = np.asarray(getattr(variables, kind))[
                2:-2, 2:-2, :, int(variables.tau)
            ][wet]
            assert np.count_nonzero(values < 0) == metrics["negatives"][-1]
            assert values.min() == metrics["final_minimum"]
            assert sum(metrics["final_crossings_by_stage"]) == metrics["negatives"][-1]
            assert not metrics["wet_nonfinite"]
            row[kind] = metrics
        volumes = np.asarray(variables.area_t)[2:-2, 2:-2, None] * np.asarray(variables.dzw)[None, None, :]
        volumes[..., -1] *= 0.5
        volumes *= wet
        def energy_field(name, slot=None):
            value = np.asarray(getattr(variables, name))[2:-2, 2:-2]
            return value if slot is None else value[..., int(slot)]
        wave = energy_field("E_iw", variables.tau)
        floor = energy_field("tke_floor_work")
        row.update(wave_negative_cells=int(np.count_nonzero(wet & (wave < 0))),
            wave_energy_min=float(wave[wet].min()),
            wave_dissipation_integral=float(np.sum(volumes * energy_field("iw_diss"))),
            tke_floor_integral=float(np.sum(volumes * floor)),
            tke_floor_max=float(floor[wet].max()),
            zonal_velocity_max=float(np.max(np.abs(energy_field("u", variables.tau)))),
            meridional_velocity_max=float(np.max(np.abs(energy_field("v", variables.tau)))))
        report["steps"].append(row)
        record(args.destination, report)
        print(i, row["tke"]["negatives"][-1], row["eke"]["negatives"][-1], flush=True)
    report["status"] = "completed_matched_horizon"
    record(args.destination, report)


if __name__ == "__main__":
    main()
