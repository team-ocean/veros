"""Screen the anisotropic smooth passage with native evolving tracer density."""

import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from passage_aligned_section_v2 import flux
from passage_anisotropic_native_v1 import scaled_factory, snapshot
from passage_prescribed_density_runtime_v1 import checked, pressure_variants, ref, setup_factory


def sections(raw, cuts, relative_tolerance):
    x, y = raw["xu"], raw["yt"]
    dx, dy, dz = (int(raw[name]) for name in ("dx", "dy", "dz"))
    wet_y = (y >= 40000) & (y < 80000)
    wet_z = (raw["zw"] <= 0) & (raw["zw"] - dz >= -175)
    area = dy * dz * (wet_y[:, None] & wet_z)
    assert area.sum() == 7e6
    tolerance = dict(rtol=1e-12, atol=1e-12)
    result = {}
    for cut in cuts:
        (face,) = np.flatnonzero(x == cut)
        np.testing.assert_array_equal(raw["hfacU"][face], area > 0)
        flow = flux(raw["u"][face].astype(np.longdouble) * area / 1e6, tolerance=tolerance)
        storage = (raw["surface_pressure_change"][:face + 1].astype(np.longdouble) *
            raw["surface_wet"][:face + 1]).sum() * (dx * dy) / (75 * np.longdouble("9.81") * 1e6)
        assert abs(flow["net"] + storage) <= relative_tolerance * max(flow["eastward"], flow["westward"], abs(storage), 1e-6)
        result[str(cut)] = {**flow, "storage": float(storage)}
    return result


def trajectory(directory, parent_spec, expected, spec, lane, save, *, along):
    import jax
    import jax.numpy as jnp
    from benchmarks.ad_demos import passage_response

    directory.mkdir()
    factory = scaled_factory if along else setup_factory
    simulation, lane["setup_transform"] = factory(directory, parent_spec)
    module, coupled, _, lane["pressure_transform"] = pressure_variants(directory, parent_spec)
    assert module.prepare_forcing is coupled
    model = simulation(refinement=4, vertical_refinement=2, time_refinement=4)
    vs, settings = model.state.variables, model.state.settings
    assert (settings.nx, settings.ny, settings.nz, settings.dt_mom) == (48, 24 if along else 48, 32, 75)
    for name in ("u", "v", "w", "du", "dv", "psi", "surface_taux", "surface_tauy"):
        assert not np.any(np.asarray(getattr(vs, name))), name
    owned = np.s_[2:-2, 2:-2, :]
    initial = {name: np.asarray(getattr(vs, name)[owned + (vs.tau,)]) for name in ("temp", "salt", "rho")}
    initial.update(xt=np.asarray(vs.xt[2:-2]), yt=np.asarray(vs.yt[2:-2]), hfacT=np.asarray(vs.hfacT[owned]))
    update, _ = coupled(model.state)
    initial.update(p_hydro=np.asarray(update.p_hydro[owned]),
        du=np.asarray(update.du[2:-3, 2:-2, :, vs.tau]), dv=np.asarray(update.dv[2:-2, 2:-3, :, vs.tau]))
    errors = {name: float(np.max(np.abs(actual - expected[name]))) for name, actual in initial.items()}
    lane["initial_absolute_errors"] = errors
    assert all(value <= spec["initial_tolerances"][name] for name, value in errors.items())
    volume = np.asarray(vs.area_t[2:-2, 2:-2, None] * vs.dzt * vs.hfacT[owned])
    inventory = np.asarray([np.sum(initial[name] * volume) for name in ("temp", "salt")])
    np.testing.assert_allclose(inventory, [97359750000000, 372050000000000], rtol=4e-15, atol=0)
    density = np.array(vs.rho[..., vs.tau], copy=True)
    first_pressure = np.array(update.p_hydro, copy=True)

    @jax.jit
    def metrics(current):
        cv = current.variables
        u = jnp.max(abs(cv.u[owned + (cv.tau,)]) / cv.dxt[2:-2, None, None])
        v = jnp.max(abs(cv.v[owned + (cv.tau,)]) / cv.dyt[None, 2:-2, None])
        wet = cv.maskW[owned]
        dz = cv.dzt * jnp.where(wet, cv.hfacT[owned], 1)
        w = jnp.max(abs(cv.w[owned + (cv.tau,)]) * wet / dz)
        amounts = [jnp.sum(getattr(cv, name)[owned + (cv.tau,)] * volume) for name in ("temp", "salt")]
        return jnp.asarray([*amounts, jnp.maximum(jnp.maximum(u, v), w) * 75])

    prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
    carry = prepared.pack(model.state)
    lane.update(steps=0, maximum_CFL=0, maximum_inventory_relative_drift=0, west_flow_sv=[])
    save()
    for _ in range(spec["steps_per_grid"]):
        cv = carry.variables
        previous = cv.psi[..., cv.tau]
        carry, _ = prepared.step(carry)
        lane["steps"] += 1
        prepared.check_status(carry)
        cv = carry.variables
        flow = np.asarray(passage_response.diagnostics(cv, refinement=4, dt_seconds=75, previous_pressure=previous))
        if lane["steps"] == 1 and along:
            preflight = json.loads(checked(spec["cpu_preflight"]).read_text())
            evidence = json.loads(checked(preflight["report"]).read_text())
            with np.load(checked(evidence["coupled_first"])) as data:
                assert all(np.asarray(getattr(cv, name)).tobytes() == data[name].tobytes() for name in data.files)
            lane["candidate_first_step_bitwise"] = True
        numerics = np.asarray(metrics(carry))
        drift = float(np.max(np.abs(numerics[:2] / inventory - 1)))
        cfl = float(numerics[2])
        assert np.isfinite(flow).all() and cfl <= .5 and drift <= 1e-12
        assert abs(flow[2] + flow[4]) <= spec["storage_relative_tolerance"] * max(flow[0], flow[1], abs(flow[4]), 1e-6)
        lane["maximum_CFL"] = max(lane["maximum_CFL"], cfl)
        lane["maximum_inventory_relative_drift"] = max(lane["maximum_inventory_relative_drift"], drift)
        lane["west_flow_sv"].append(flow.tolist())
        if lane["steps"] % 16 == 0:
            save()

    cv = carry.variables
    lane["endpoint_max_density_change_kg_m3"] = float(np.max(np.abs(np.asarray(cv.rho[..., cv.tau]) - density)))
    lane["endpoint_max_hydrostatic_pressure_change_m2_s2"] = float(np.max(np.abs(np.asarray(cv.p_hydro) - first_pressure)))
    assert lane["endpoint_max_density_change_kg_m3"] > 0 and lane["endpoint_max_hydrostatic_pressure_change_m2_s2"] > 0
    inner = np.s_[2:-2, 2:-2]
    endpoint = dict(xu=np.asarray(cv.xu[2:-2]), yt=np.asarray(cv.yt[2:-2]), zw=np.asarray(cv.zw),
        dx=int(cv.dxt[2]), dy=int(cv.dyt[2]), dz=int(cv.dzt[0]),
        u=np.asarray(cv.u[owned + (cv.tau,)]), hfacU=np.asarray(cv.hfacU[owned]),
        surface_pressure_change=np.asarray(cv.psi[inner + (cv.tau,)] - previous[inner]),
        surface_wet=np.asarray(cv.maskT[inner + (-1,)]))
    lane["endpoint"] = snapshot(directory, "endpoint-fields", endpoint)
    with np.load(checked(lane["endpoint"])) as data:
        lane["sections"] = sections(data, spec["cuts_m"], spec["storage_relative_tolerance"])
    np.testing.assert_allclose(list(lane["sections"][str(spec["cuts_m"][0])].values()), lane["west_flow_sv"][-1], rtol=0, atol=1e-12)
    save()


def run(sources, output, spec, report, save):
    import gc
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

    reference = next(row for row in parent["runs"] if row["horizontal_refinement"] == 4)
    with np.load(checked(spec["square_initial"])) as initial:
        report["stage"] = "coupled_square_cpu"
        save()
        trajectory(output / "square", parent_spec, initial, spec, report["square"], save, along=False)
    archived_west = np.asarray([sample["flow_sv"] for sample in reference["samples"]])
    replay = float(np.max(np.abs(archived_west - report["square"]["west_flow_sv"])))
    report["square_west_cpu_cuda_maximum_absolute_difference_sv"] = replay
    assert replay <= spec["square_cpu_cuda_abs_sv"]
    aligned = json.loads(checked(spec["archived_three_sections"]).read_text())
    archived_end = aligned["families"]["smooth"]["fine"]["sections"]
    report["square_endpoint_three_section_cpu_cuda_maximum_absolute_difference_sv"] = max(
        abs(report["square"]["sections"][str(cut)][component] - archived_end[str(cut)]["entire"][component])
        for cut in spec["cuts_m"] for component in ("eastward", "westward", "net", "paired"))
    assert report["square_endpoint_three_section_cpu_cuda_maximum_absolute_difference_sv"] <= spec["square_cpu_cuda_abs_sv"]
    jax.clear_caches()
    gc.collect()

    report["stage"] = "coupled_anisotropic_cpu"
    save()
    with np.load(checked(spec["initial_oracle"])) as initial:
        trajectory(output / "along", parent_spec, initial, spec, report["along"], save, along=True)
    relative = {}
    for cut, target in report["square"]["sections"].items():
        candidate = report["along"]["sections"][cut]
        relative[cut] = {quantity: abs(candidate[quantity] / target[quantity] - 1)
            for quantity in ("eastward", "westward", "paired") if target[quantity] > 0}
        assert len(relative[cut]) == 3, cut
    report["endpoint_relative_errors"] = relative
    report["anisotropic_coupled_screen_passes"] = all(error <= spec["comparison_fraction"]
        for values in relative.values() for error in values.values())
    report.update(status="measured", stage="complete")


def main():
    source_root, path, output = (Path(value).resolve() for value in sys.argv[1:])
    spec = json.loads(path.read_text())
    output.mkdir()
    report = dict(status="running", stage="source_verified_by_guard", specification=ref(path), producer=ref(__file__),
        square={}, along={}, AD_calls=0, optimization_calls=0, original_coupled_gate_passes=False)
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
