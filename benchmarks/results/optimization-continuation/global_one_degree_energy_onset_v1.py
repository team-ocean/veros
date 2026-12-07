"""Observe the first sign changes in the stock 1-degree turbulence updates."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
import time

import jax
import numpy as np
import scipy

REVISION = "875bfd54a6b60d9ce8df339c1bd43d986bacb594"
FORCING_MD5 = "1fc86f88acd820da078c8da5873cfa01"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(destination, report):
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(destination)


def observe_stage(
    kind, mask, incoming, rhs, implicit, pre_advection, final, sources, npx
):
    index = npx.argmin(npx.where(mask, final, npx.inf))
    stages = (incoming, rhs, implicit, pre_advection, final)
    at_minimum = tuple(field.reshape(-1)[index] for field in stages)
    counts = tuple(npx.sum(mask & (field < 0)) for field in stages)
    summary = dict(
        wet=npx.sum(mask),
        negatives=counts,
        final_minimum=at_minimum[-1],
        final_maximum=npx.max(npx.where(mask, final, -npx.inf)),
        wet_nonfinite=npx.sum(mask & ~npx.isfinite(final)),
        argmin=npx.unravel_index(index, final.shape),
        stage_values_at_final_minimum=at_minimum,
        final_crossings_by_stage=(
            npx.sum(mask & (final < 0) & (implicit < 0)),
            npx.sum(mask & (final < 0) & (implicit >= 0) & (pre_advection < 0)),
            npx.sum(mask & (final < 0) & (implicit >= 0) & (pre_advection >= 0)),
        ),
        sources_at_final_minimum={
            name: field.reshape(-1)[index] for name, field in sources.items()
        },
    )
    if kind == "tke":
        interior = mask[..., :-1]
        conversion = sources["P_diss_v"][..., :-1]
        summary.update(
            interior_nonzero_advection_work=npx.sum(
                interior & (sources["P_diss_adv"][..., :-1] != 0)
            ),
            interior_negative_rhs=npx.sum(interior & (rhs[..., :-1] < 0)),
            interior_negative_rhs_without_vertical_conversion=npx.sum(
                interior & (rhs[..., :-1] + conversion < 0)
            ),
            interior_negative_rhs_without_both_vertical_terms=npx.sum(
                interior
                & (rhs[..., :-1] + conversion + sources["P_diss_nonlin"][..., :-1] < 0)
            ),
        )
    return summary


def instrument(module, field, callback):
    name = f"integrate_{field}_kernel"
    path = Path(module.__file__)
    function = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    original_ast = ast.dump(function)
    namespace = dict(
        vars(module), observe_stage=observe_stage, jax=jax, record_stage=callback
    )
    before_advection = ast.parse(
        f"pre_advection = vs.{field}[2:-2, 2:-2, :, vs.taup1]"
    ).body
    advection_index = next(
        i
        for i, node in enumerate(function.body)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == f"settings.enable_{field}_superbee_advection"
    )
    saved_sources = {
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
    sources = ast.parse(
        "{"
        + ", ".join(
            f"{source!r}: {dt} * vs.{source}[2:-2, 2:-2]" for source in saved_sources
        )
        + "}",
        mode="eval",
    )
    at_return = ast.parse(f"""
jax.debug.callback(record_stage, vs.itt, observe_stage(
    {field!r}, water_mask, vs.{field}[2:-2, 2:-2, :, vs.tau], d_tri, sol,
    pre_advection, vs.{field}[2:-2, 2:-2, :, vs.taup1], {ast.unparse(sources)}, npx))
""").body
    assert isinstance(function.body[-1], ast.Return)
    function.body[-1:-1] = at_return
    function.body[advection_index:advection_index] = before_advection
    compiled = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(compiled, str(path), "exec"), namespace)
    del function.body[advection_index]
    del function.body[-2]
    assert ast.dump(function) == original_ast
    setattr(module, name, namespace[name])
    return digest(path)


def observe_endpoint(field, mask):
    import jax.numpy as jnp

    interior = field[2:-2, 2:-2]
    return jax.device_get(
        (jnp.sum(mask & (interior < 0)), jnp.min(jnp.where(mask, interior, jnp.inf)))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--steps", type=int, default=48, choices=range(1, 49), metavar="1–48"
    )
    args = parser.parse_args()

    from veros import runtime_settings
    from veros.core import eke, tke
    from veros.core.special.tdma_ import HAS_CPU_EXT
    from veros.setups.global_1deg import GlobalOneDegreeSetup
    from veros.tools.assets import ASSET_DIRECTORY

    assert (
        runtime_settings.backend == "jax" and runtime_settings.float_type == "float64"
    )
    assert jax.default_backend() == "cpu" and HAS_CPU_EXT
    asset = Path(ASSET_DIRECTORY) / "global_1deg" / "forcing_1deg_global.nc"
    assert hashlib.md5(asset.read_bytes()).hexdigest() == FORCING_MD5
    callback_results = {"tke": {}, "eke": {}}

    def receive(kind):
        def save(iteration, row):
            callback_results[kind][int(iteration) + 1] = jax.tree.map(
                lambda x: np.asarray(x).item(), row
            )

        return save

    kernels = {
        kind: instrument(module, kind, receive(kind))
        for kind, module in (("tke", tke), ("eke", eke))
    }
    report = dict(
        status="setup",
        revision=REVISION,
        forcing_md5=FORCING_MD5,
        forced_asset_sha256=digest(asset),
        producer_sha256=digest(Path(__file__)),
        stock_kernel_sha256=kernels,
        cpu_tdma="native_cython",
        jax=jax.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        steps=[],
        AD_calls=0,
    )
    record(args.destination, report)
    setup = GlobalOneDegreeSetup()
    setup.setup()
    state = setup.state
    assert state.settings.dt_mom == state.settings.dt_tracer == 1800
    assert not state.settings.enable_idemix
    assert tuple(state.dimensions[key] for key in ("xt", "yt", "zt")) == (360, 160, 115)
    variables = state.variables
    report["status"] = "in_progress"
    record(args.destination, report)
    endpoint = jax.jit(observe_endpoint)
    for i in range(1, args.steps + 1):
        start = time.monotonic()
        setup.step(state)
        jax.effects_barrier()
        row = dict(step=i, seconds=time.monotonic() - start)
        for kind in ("tke", "eke"):
            metrics = callback_results[kind].pop(i)
            count, minimum = endpoint(
                getattr(variables, kind)[..., variables.tau],
                variables.maskW[2:-2, 2:-2],
            )
            assert int(count) == metrics["negatives"][-1]
            assert float(minimum) == metrics["final_minimum"]
            assert sum(metrics["final_crossings_by_stage"]) == int(count)
            assert not metrics["wet_nonfinite"]
            row[kind] = metrics
        report["steps"].append(row)
        record(args.destination, report)
        print(i, row["tke"]["negatives"][-1], row["eke"]["negatives"][-1], flush=True)
        if row["eke"]["negatives"][-1]:
            report["status"] = "observed_first_negative_eke_endpoint"
            break
    else:
        report["status"] = "step_cap_reached"
    record(args.destination, report)


if __name__ == "__main__":
    main()
