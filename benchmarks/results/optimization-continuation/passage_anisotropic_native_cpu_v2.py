"""Measure both fixed-density grids on CPU and cross-check the saved CUDA reference."""

import gc
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from passage_anisotropic_native_v1 import scaled_factory, snapshot
from passage_anisotropic_native_v1_verify import comparison, transport
from passage_prescribed_density_runtime_v1 import FIELD, checked, pressure_variants, ref, setup_factory


def trajectory(directory, parent_spec, expected, spec, report, save, *, anisotropic):
    import jax
    import jax.numpy as jnp
    from benchmarks.ad_demos import passage_response

    directory.mkdir()
    factory = scaled_factory if anisotropic else setup_factory
    simulation, report["setup_transform"] = factory(directory, parent_spec)
    module, _, prescribed, report["pressure_transform"] = pressure_variants(directory, parent_spec)
    model = simulation(refinement=4, vertical_refinement=2, time_refinement=4)
    vs, settings = model.state.variables, model.state.settings
    assert (settings.nx, settings.ny, settings.nz, settings.dt_mom) == (48, 24 if anisotropic else 48, 32, 75)
    for name in ("u", "v", "w", "du", "dv", "psi", "surface_taux", "surface_tauy"):
        assert not np.any(np.asarray(getattr(vs, name))), name
    owned = np.s_[2:-2, 2:-2, :]
    initial = {name: np.asarray(getattr(vs, name)[owned + (vs.tau,)]) for name in ("temp", "salt", "rho")}
    initial.update(xt=np.asarray(vs.xt[2:-2]), yt=np.asarray(vs.yt[2:-2]), hfacT=np.asarray(vs.hfacT[owned]))
    update, forcing = module.prepare_forcing(model.state)
    initial.update(p_hydro=np.asarray(update.p_hydro[owned]),
        du=np.asarray(update.du[2:-3, 2:-2, :, vs.tau]), dv=np.asarray(update.dv[2:-2, 2:-3, :, vs.tau]))
    errors = {name: float(np.max(np.abs(actual - expected[name]))) for name, actual in initial.items()}
    report["initial_absolute_errors"] = errors
    assert all(value <= spec["initial_tolerances"][name] for name, value in errors.items()), errors
    report["initial"] = snapshot(directory, "initial", initial)

    density = np.array(vs.rho[..., vs.tau], copy=True)
    with vs.unlock():
        setattr(vs, FIELD, jnp.asarray(density))
    module.prepare_forcing = prescribed
    fixed_update, fixed_forcing = module.prepare_forcing(model.state)
    for name in ("p_hydro", "du", "dv"):
        assert np.asarray(getattr(update, name)).tobytes() == np.asarray(getattr(fixed_update, name)).tobytes(), name
    assert np.asarray(forcing).tobytes() == np.asarray(fixed_forcing).tobytes()
    del update, fixed_update, forcing, fixed_forcing

    entrance = passage_response.RIDGE * 4 + 1
    west = np.s_[2:entrance + 1, 2:-2]
    face_area = np.asarray(vs.dyt[2:-2, None] * vs.dzt * vs.hfacU[entrance, 2:-2])
    west_surface_area = np.asarray(vs.area_t[west] * vs.maskT[west + (-1,)])
    assert face_area.sum() == 7e6
    volume = np.asarray(vs.area_t[2:-2, 2:-2, None] * vs.dzt * vs.hfacT[owned])
    inventory = np.asarray([np.sum(initial[name] * volume) for name in ("temp", "salt")])
    np.testing.assert_allclose(inventory, [97359750000000, 372050000000000], rtol=4e-15, atol=0)
    report["initial_inventory"] = inventory.tolist()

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
    velocities, pressures, flows = [], [np.asarray(vs.psi[west + (vs.tau,)])], []
    density_bytes = density.tobytes()
    report.update(steps=0, maximum_CFL=0, maximum_inventory_relative_drift=0)
    save()
    for index in range(spec["steps_per_grid"]):
        cv = carry.variables
        previous = cv.psi[..., cv.tau]
        carry, _ = prepared.step(carry)
        report["steps"] += 1
        prepared.check_status(carry)
        cv = carry.variables
        pressure_bytes = np.asarray(cv.p_hydro).tobytes()
        values = np.asarray(passage_response.diagnostics(cv, refinement=4, dt_seconds=75, previous_pressure=previous))
        if index == 0:
            fixed_pressure = pressure_bytes
            if anisotropic:
                preflight = json.loads(checked(spec["cpu_preflight"]).read_text())
                prior = json.loads(checked(preflight["report"]).read_text())
                with np.load(checked(prior["prescribed_first"])) as data:
                    assert all(np.asarray(getattr(cv, name)).tobytes() == data[name].tobytes() for name in data.files)
                report["first_step_matches_cpu_preflight_bitwise"] = True
                save()
        assert pressure_bytes == fixed_pressure and np.asarray(getattr(cv, FIELD)).tobytes() == density_bytes
        numbers = np.asarray(metrics(carry))
        drift = float(np.max(np.abs(numbers[:2] / inventory - 1)))
        cfl = float(numbers[2])
        assert np.isfinite(values).all() and cfl <= .5 and drift <= 1e-12
        balance = abs(values[2] + values[4])
        assert balance <= 1e-5 * max(values[0], values[1], abs(values[4]), 1e-6)
        report["maximum_inventory_relative_drift"] = max(report["maximum_inventory_relative_drift"], drift)
        report["maximum_CFL"] = max(report["maximum_CFL"], cfl)
        velocities.append(np.asarray(cv.u[entrance, 2:-2, :, cv.tau]))
        pressures.append(np.asarray(cv.psi[west + (cv.tau,)]))
        flows.append(values)
        if (index + 1) % 16 == 0:
            save()

    report["raw"] = snapshot(directory, "transport-fields", dict(face_area=face_area,
        west_surface_area=west_surface_area, velocity=np.asarray(velocities), pressure=np.asarray(pressures),
        flow=np.asarray(flows), gravity=settings.grav, dt_seconds=settings.dt_mom))
    with np.load(checked(report["raw"])) as saved:
        recovered = transport(saved)
        mismatch = np.max(np.abs(recovered - saved["flow"]), axis=0)
    assert np.all(mismatch <= spec["reconstruction_abs_sv"]), mismatch
    report["maximum_reconstruction_errors_sv"] = mismatch.astype(float).tolist()
    report["maximum_storage_balance_residual_sv"] = float(np.max(np.abs(recovered[:, 2] + recovered[:, 4])))
    save()
    return recovered


def run(source_root, directory, spec, report, save):
    import jax
    from benchmarks.ad_demos.baseline import configure

    configure("cpu")
    import veros
    assert Path(veros.__file__).is_relative_to(source_root)
    assert jax.config.x64_enabled and all(device.platform == "cpu" for device in jax.devices())
    parent = json.loads(checked(spec["parent"]).read_text())
    parent_spec = json.loads(checked(parent["specification"]).read_text())
    provenance = parent["provenance"]
    assert (jax.__version__, np.__version__, sys.version, sys.executable) == (
        provenance["versions"]["jax"], provenance["versions"]["numpy"], provenance["python"], provenance["executable"])
    old_helper = checked(parent_spec["pressure_helper"])
    parent_spec["pressure_helper"] = ref(source_root / "benchmarks/ad_demos" / old_helper.name)
    assert parent_spec["pressure_helper"]["sha256"] == ref(old_helper)["sha256"]

    reference = next(row for row in parent["runs"] if row["horizontal_refinement"] == 4)
    owned = np.s_[2:-2, 2:-2, :]
    with np.load(checked(reference["initial"])) as initial, np.load(checked(reference["prescribed_initial_pressure"])) as raw:
        tau = int(initial["tau"])
        target = {name: initial[name][owned + (tau,)] for name in ("temp", "salt", "rho")}
        target.update(xt=initial["xt"][2:-2], yt=initial["yt"][2:-2], hfacT=initial["hfacT"][owned],
            p_hydro=raw["p_hydro"][owned], du=raw["du"][2:-3, 2:-2, :, tau], dv=raw["dv"][2:-2, 2:-3, :, tau])
    report["stage"] = "square_grid_cpu_to_archived_cuda"
    save()
    square = trajectory(directory / "square", parent_spec, target, spec, report["square"], save, anisotropic=False)
    archived = np.asarray([sample["flow_sv"] for sample in reference["samples"]])
    assert square.shape == archived.shape == (192, 5)
    discrepancy = np.max(np.abs(square - archived), axis=0)
    report["square_cpu_vs_archived_cuda_maximum_absolute_errors_sv"] = discrepancy.astype(float).tolist()
    save()
    assert np.all(discrepancy <= spec["square_cpu_cuda_abs_sv"]), discrepancy
    jax.clear_caches()
    gc.collect()

    report["stage"] = "anisotropic_cpu"
    save()
    with np.load(checked(spec["initial_oracle"])) as oracle:
        candidate = trajectory(directory / "along", parent_spec, oracle, spec, report["along"], save, anisotropic=True)
    square_as_reference = dict(runs=[dict(horizontal_refinement=4, samples=[dict(flow_sv=row) for row in square])])
    report["relative_to_native_cpu_square"] = comparison(candidate, square_as_reference, spec["comparison_fraction"])
    report["relative_to_archived_cuda_square"] = comparison(candidate, parent, spec["comparison_fraction"])
    report.update(status="verified", stage="complete")


def main():
    source_root, path, directory = (Path(value).resolve() for value in sys.argv[1:])
    spec = json.loads(path.read_text())
    directory.mkdir()
    report = dict(status="running", stage="source_verified_by_guard", specification=ref(path), producer=ref(__file__),
        square={}, along={}, AD_calls=0, optimization_calls=0, original_coupled_gate_passes=False)
    began = time.monotonic()

    def save():
        report["seconds"] = time.monotonic() - began
        pending = directory / "result.tmp"
        pending.write_text(json.dumps(report, indent=2) + "\n")
        pending.replace(directory / "result.json")

    try:
        run(source_root, directory, spec, report, save)
    except Exception as error:
        report.update(status="failed", error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
