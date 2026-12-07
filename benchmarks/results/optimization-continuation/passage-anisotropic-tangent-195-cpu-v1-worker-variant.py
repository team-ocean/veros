"""Measure the fixed-topology aperture tangent and independent native differences."""

import gc
import json
from pathlib import Path
import sys
import time
import traceback
from types import FunctionType

import numpy as np

from passage_anisotropic_finite_cpu_v1 import finite_trajectory, oracle
from passage_anisotropic_native_v1 import scaled_factory, snapshot
from passage_prescribed_density_runtime_v1 import checked, pressure_variants, ref


def tangent(output, parent_spec, spec, report, save):
    import jax
    import jax.numpy as jnp
    from benchmarks.ad_demos import passage_response
    from benchmarks.ad_demos.passage import exchange_components

    output.mkdir()
    simulation, report["setup_transform"] = scaled_factory(output, parent_spec)
    _, _, _, report["pressure_transform"] = pressure_variants(output, parent_spec)
    model = simulation(depth_m=spec["anchor_depth_m"], refinement=4, vertical_refinement=2, time_refinement=4)
    prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
    original = prepared.pack(model.state)
    layout = original.variables
    aperture = (layout.xt[2:-2, None] > 60000) & (layout.xt[2:-2, None] < 70000) & (
        (layout.yt[None, 2:-2] > 40000) & (layout.yt[None, 2:-2] < 80000))
    minimum, maximum = prepared.bathymetry_bounds(original)
    low = float(np.max(np.asarray(minimum)[np.asarray(aperture)]))
    high = float(np.min(np.asarray(maximum)[np.asarray(aperture)]))
    extent = max(spec["FD_scales_m"])
    assert low < spec["anchor_depth_m"] - extent < spec["anchor_depth_m"] + extent < high
    report["aperture_bounds_m"] = [low, high]

    base_control = passage_response.controlled
    smooth = simulation.__globals__["initial_tracers"]
    control = FunctionType(base_control.__code__, {**base_control.__globals__, "initial_tracers": smooth},
        "controlled_smooth_depth", base_control.__defaults__)
    control.__kwdefaults__ = base_control.__kwdefaults__
    move = jax.jit(lambda depth: control(prepared, original, depth))
    carry, direction = jax.jvp(move, (jnp.asarray(float(spec["anchor_depth_m"])),), (jnp.asarray(1.0),))
    report["initial_AD_calls"] = 1
    prepared.check_status(carry)
    differences = {}
    for key, before in original.variables.items():
        native = np.asarray(before)
        controlled = np.asarray(getattr(carry.variables, key))
        if np.issubdtype(native.dtype, np.floating):
            maximum = float(np.max(np.abs(controlled - native), initial=0))
            if maximum:
                differences[key] = maximum
            assert np.allclose(native, controlled, rtol=0, atol=1e-12), (key, maximum)
        else:
            assert np.array_equal(native, controlled), key
    report["nonzero_initial_reconstruction_field_errors"] = differences
    report["geometry_inventory_derivative"] = dict(
        occupied_volume_m3_per_m=float(jnp.sum(direction.variables.hfacT[2:-2, 2:-2] *
            layout.area_t[2:-2, 2:-2, None] * layout.dzt)))
    assert report["geometry_inventory_derivative"]["occupied_volume_m3_per_m"] == 10000 * 40000

    def observe(cv):
        rows = []
        for cut in spec["cuts_m"]:
            face = cut // 2500 + 1
            area = cv.dyt[2:-2, None] * cv.dzt * cv.hfacU[face, 2:-2]
            flow = exchange_components(cv.u[face, 2:-2, :, cv.tau], area)
            west = np.s_[2:face + 1, 2:-2]
            elevation = (cv.psi[west + (cv.tau,)] - cv.psi[west + (cv.taum1,)]) / 9.81
            storage = jnp.sum(cv.area_t[west] * cv.maskT[west + (-1,)] * elevation) / 75
            rows.append(jnp.stack((*flow.values(), storage)) / 1e6)
        return jnp.stack(rows)

    step = jax.jit(lambda state, tangent: jax.jvp(lambda carry: prepared.step(carry)[0], (state,), (tangent,)))
    report["tangent_steps"] = 0
    save()
    for _ in range(spec["steps_per_grid"]):
        carry, direction = step(carry, direction)
        report["tangent_steps"] += 1
        prepared.check_status(carry)
        if report["tangent_steps"] % 16 == 0:
            save()

    cv, dc = carry.variables, direction.variables
    values, derivative = jax.jvp(observe, (cv,), (dc,))
    report["terminal_AD_calls"] = 1
    values, derivative = np.asarray(values), np.asarray(derivative)
    assert np.isfinite(derivative).all()
    report["tangent_value_sv"] = values.tolist()
    report["tangent_derivative_sv_per_m"] = derivative.tolist()
    archive = json.loads(checked(spec["finite_report"]).read_text())
    lane = archive["depths"][str(spec["anchor_depth_m"])]["along"]
    archived = [list(lane["sections"][str(cut)].values()) for cut in spec["cuts_m"]]
    report["archived_native_flow_maximum_error_sv"] = float(np.max(np.abs(values - archived)))
    np.testing.assert_allclose(values, archived, rtol=1e-10, atol=1e-9)
    owned = np.s_[2:-2, 2:-2, :]
    surface = np.s_[2:-2, 2:-2]
    endpoint_arrays = dict(velocity=np.asarray(cv.u[owned + (cv.tau,)]), u_tangent=np.asarray(dc.u[owned + (cv.tau,)]),
        fraction=np.asarray(cv.hfacU[owned]), fraction_tangent=np.asarray(dc.hfacU[owned]),
        pressure_change=np.asarray(cv.psi[surface + (cv.tau,)] - cv.psi[surface + (cv.taum1,)]),
        pressure_change_tangent=np.asarray(dc.psi[surface + (cv.tau,)] - dc.psi[surface + (cv.taum1,)]))
    with np.load(checked(lane["endpoint"])) as previous:
        for name, old in (("velocity", "u"), ("fraction", "hfacU"), ("pressure_change", "surface_pressure_change")):
            np.testing.assert_allclose(endpoint_arrays[name], previous[old], rtol=0, atol=1e-9)
    report["tangent_endpoint"] = snapshot(output, "tangent-endpoint", endpoint_arrays)
    save()


def run(sources, output, spec, report, save):
    import jax
    from benchmarks.ad_demos.baseline import configure

    configure("cpu")
    import veros
    assert Path(veros.__file__).is_relative_to(sources)
    assert jax.config.x64_enabled and all(device.platform == "cpu" for device in jax.devices())
    parent = json.loads(checked(spec["parent"]).read_text())
    fixed = json.loads(checked(spec["fixed_density_report"]).read_text())
    assert parent["provenance"]["source_sha256"] == fixed["provenance"]["source_sha256"]
    assert jax.__version__ == parent["provenance"]["versions"]["jax"]
    assert np.__version__ == parent["provenance"]["versions"]["numpy"]
    parent_spec = json.loads(checked(fixed["specification"]).read_text())
    old_helper = checked(parent_spec["pressure_helper"])
    parent_spec["pressure_helper"] = ref(sources / "benchmarks/ad_demos" / old_helper.name)
    assert parent_spec["pressure_helper"]["sha256"] == ref(old_helper)["sha256"]

    trajectory, report["transformed_trajectory"] = finite_trajectory(spec, output)
    jax.clear_caches()
    gc.collect()
    for scale in spec["FD_scales_m"]:
        for sign in (-1, 1):
            depth = spec["anchor_depth_m"] + sign * scale
            report["stage"] = f"native_{depth:g}m"
            lane = report["ordinary"][str(depth)] = {}
            save()
            trajectory(output / report["stage"], parent_spec, oracle(depth, 5000), spec, lane, save, along=True, depth=depth)
            jax.clear_caches()
            gc.collect()
    report["ordinary_branch_audit"] = branches(spec, report)
    report["stage"] = "coupled_195m_tangent"
    save()
    tangent(output / "tangent", parent_spec, spec, report, save)
    report.update(status="measured", stage="complete")


def main():
    source_root, path, output = (Path(value).resolve() for value in sys.argv[1:])
    spec = json.loads(path.read_text())
    output.mkdir()
    report = dict(status="running", stage="source_verified_by_guard", specification=ref(path), producer=ref(__file__),
        ordinary={}, reverse_calls=0, optimization_calls=0, original_coupled_gate_passes=False)
    began = time.monotonic()

    def save():
        report["seconds"] = time.monotonic() - began
        pending = output / "result.tmp"
        pending.write_text(json.dumps(report, indent=2) + "\n")
        pending.replace(output / "result.json")

    try:
        run(source_root, output, spec, report, save)
    except Exception as error:
        report.update(status="failed", error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
