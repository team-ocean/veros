"""Run the bounded along-passage refinement with native velocity and storage."""

import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from passage_prescribed_density_runtime_v1 import FIELD, checked, ref, setup_factory, pressure_variants

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "passage-anisotropic-native-v1-specification.json"
DESTINATION = ROOT / "passage-anisotropic-native-v1-gpu"


def scaled_factory(directory, parent_spec):
    source = checked(parent_spec["factory_source"]).read_text()
    changes = (
        ("    r = refinement\n", "    r = refinement\n    ry = 2\n", 1),
        ("NY * r,", "NY * ry,", 1),
        ("settings.x_origin = settings.y_origin = WIDTH_M / r",
         "settings.x_origin, settings.y_origin = WIDTH_M / r, WIDTH_M / ry", 1),
        ("npx.full_like(vs.dyt, WIDTH_M / r)", "npx.full_like(vs.dyt, WIDTH_M / ry)", 1),
        ("GAP.start * r + 2", "GAP.start * ry + 2", 2),
        ("GAP.stop * r + 2", "GAP.stop * ry + 2", 2),
    )
    for before, after, count in changes:
        assert source.count(before) == count, before
        source = source.replace(before, after)
    candidate = directory / "along_passage_setup.py"
    candidate.write_text(source)
    return setup_factory(directory, {**parent_spec, "factory_source": ref(candidate)})


def snapshot(directory, label, values):
    path = directory / (label + ".npz")
    np.savez_compressed(path, **values)
    return ref(path)


def run(archive_root, spec, report, save, directory):
    import jax
    import jax.numpy as jnp
    from benchmarks.ad_demos.baseline import configure

    device = spec.get("device", "gpu")
    configure(device)
    from benchmarks.ad_demos import passage_response
    import veros
    from veros import runtime_settings

    assert Path(veros.__file__).is_relative_to(archive_root)
    assert Path(passage_response.__file__).is_relative_to(archive_root)

    parent = json.loads(checked(spec["parent"]).read_text())
    parent_spec = json.loads(checked(parent["specification"]).read_text())
    pressure_helper = checked(parent_spec["pressure_helper"])
    parent_spec["pressure_helper"] = ref(archive_root / pressure_helper.relative_to(ROOT.parents[2]))
    assert parent_spec["pressure_helper"]["sha256"] == ref(pressure_helper)["sha256"]
    report["runtime"] = dict(jax=jax.__version__, numpy=np.__version__, python=sys.version, executable=sys.executable,
        devices=[str(device) for device in jax.devices()], backend=runtime_settings.backend,
        float_type=runtime_settings.float_type, linear_solver=runtime_settings.linear_solver,
        special_tdma=runtime_settings.use_special_tdma, cpu_affinity=sorted(os.sched_getaffinity(0)))
    runtime = report["runtime"]
    provenance = parent["provenance"]
    assert runtime["jax"] == provenance["versions"]["jax"]
    assert runtime["numpy"] == provenance["versions"]["numpy"]
    assert (runtime["python"], runtime["executable"]) == (provenance["python"], provenance["executable"])
    if device == "gpu":
        assert runtime["devices"] == provenance["devices"]
    else:
        assert all(target.platform == "cpu" for target in jax.devices())
    assert runtime["backend"] == "jax" and runtime["float_type"] == "float64"
    assert runtime["linear_solver"] == "scipy_jax" and runtime["special_tdma"]

    report["stage"] = "native_initialization"
    save()
    simulation, report["setup_transform"] = scaled_factory(directory, parent_spec)
    module, coupled, prescribed, report["pressure_transform"] = pressure_variants(directory, parent_spec)
    model = simulation(refinement=4, vertical_refinement=2, time_refinement=4)
    vs, settings = model.state.variables, model.state.settings
    assert (settings.nx, settings.ny, settings.nz, settings.dt_mom, settings.dt_tracer) == (48, 24, 32, 75, 75)
    for name in ("u", "v", "w", "du", "dv", "psi", "surface_taux", "surface_tauy"):
        assert not np.any(np.asarray(getattr(vs, name))), name
    owned = np.s_[2:-2, 2:-2, :]
    initial = {name: np.asarray(getattr(vs, name)[owned + (vs.tau,)]) for name in ("temp", "salt", "rho")}
    initial.update(xt=np.asarray(vs.xt[2:-2]), yt=np.asarray(vs.yt[2:-2]), hfacT=np.asarray(vs.hfacT[owned]))
    update, forcing = module.prepare_forcing(model.state)
    initial.update(p_hydro=np.asarray(update.p_hydro[owned]),
        du=np.asarray(update.du[2:-3, 2:-2, :, vs.tau]), dv=np.asarray(update.dv[2:-2, 2:-3, :, vs.tau]))
    report["pressure_evaluations"] = 1
    report["native_initial"] = snapshot(directory, "initial", initial)
    oracle_decision = json.loads(checked(spec["initial_decision"]).read_text())
    oracle_spec = json.loads(checked(spec["initial_specification"]).read_text())
    with np.load(checked(spec["initial_oracle"])) as oracle:
        errors = {name: float(np.max(np.abs(actual - oracle[name]))) for name, actual in initial.items()}
    report["initial_absolute_errors"] = errors
    tolerances = {**oracle_spec["maximum_absolute_errors"], "xt": 0, "yt": 0, "dv": 0}
    assert all(value <= tolerances[name] for name, value in errors.items()), errors
    volume = np.asarray(vs.area_t[2:-2, 2:-2, None] * vs.dzt * vs.hfacT[owned])
    inventory = np.asarray([np.sum(initial[name] * volume) for name in ("temp", "salt")])
    report["initial_inventories"] = inventory.tolist()
    target_inventory = [oracle_decision["tracer_inventories"][name] for name in ("temp", "salt")]
    np.testing.assert_allclose(inventory, target_inventory, rtol=spec["initial_inventory_relative_tolerance"], atol=0)

    density = np.array(vs.rho[..., vs.tau], copy=True)
    with vs.unlock():
        setattr(vs, FIELD, jnp.asarray(density))
    fields = (*parent_spec["first_step_momentum_fields"], "tau", "taum1", "taup1")
    previous = vs.psi[..., vs.tau]
    report["stage"] = "coupled_first_step"
    save()
    prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
    carry, _ = prepared.step(prepared.pack(model.state))
    prepared.check_status(carry)
    report["coupled_steps"] = 1
    coupled_first = {name: np.asarray(getattr(carry.variables, name)) for name in fields}
    coupled_flow = np.asarray(passage_response.diagnostics(carry.variables, refinement=4, dt_seconds=75, previous_pressure=previous))
    report["coupled_first"] = snapshot(directory, "coupled-first", coupled_first)
    save()
    del carry, prepared
    jax.clear_caches()
    gc.collect()
    assert module.prepare_forcing is coupled
    module.prepare_forcing = prescribed
    fixed_update, fixed_forcing = module.prepare_forcing(model.state)
    report["pressure_evaluations"] += 1
    for name in ("p_hydro", "du", "dv"):
        assert np.asarray(getattr(update, name)).tobytes() == np.asarray(getattr(fixed_update, name)).tobytes(), name
    assert np.asarray(forcing).tobytes() == np.asarray(fixed_forcing).tobytes()
    del update, forcing, fixed_update, fixed_forcing
    report["stage"] = "prescribed_first_step"
    save()
    prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
    carry = prepared.pack(model.state)
    entrance = passage_response.RIDGE * 4 + 1
    west = np.s_[2:entrance + 1, 2:-2]
    face_area = np.asarray(vs.dyt[2:-2, None] * vs.dzt * vs.hfacU[entrance, 2:-2])
    west_surface_area = np.asarray(vs.area_t[west] * vs.maskT[west + (-1,)])
    assert face_area.sum() == oracle_decision["shared_opening_area_m2"]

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

    density_bytes = density.tobytes()
    pressure_bytes = coupled_first["p_hydro"].tobytes()
    report["fixed_density_sha256"] = hashlib.sha256(density_bytes).hexdigest()
    report["fixed_pressure_sha256"] = hashlib.sha256(pressure_bytes).hexdigest()
    velocities, pressures, flows = [], [np.asarray(previous[west])], []
    report["samples"] = []
    steps = spec["budget"]["prescribed_steps"]
    for index in range(steps):
        previous = carry.variables.psi[..., carry.variables.tau]
        carry, _ = prepared.step(carry)
        report["prescribed_steps"] += 1
        prepared.check_status(carry)
        cv = carry.variables
        values = np.asarray(passage_response.diagnostics(cv, refinement=4, dt_seconds=75, previous_pressure=previous))
        if index == 0:
            fixed_first = {name: np.asarray(getattr(cv, name)) for name in fields}
            report["prescribed_first"] = snapshot(directory, "prescribed-first", fixed_first)
            parity = {name: fixed_first[name].tobytes() == coupled_first[name].tobytes() for name in fields}
            report["first_step_bitwise_parity"] = {**parity, "transport": values.tobytes() == coupled_flow.tobytes()}
            assert all(report["first_step_bitwise_parity"].values()), report["first_step_bitwise_parity"]
            report["stage"] = "native_trajectory"
            save()
        assert np.asarray(getattr(cv, FIELD)).tobytes() == density_bytes
        assert np.asarray(cv.p_hydro).tobytes() == pressure_bytes
        amounts_and_cfl = np.asarray(metrics(carry))
        drift = np.max(np.abs(amounts_and_cfl[:2] / inventory - 1))
        cfl = amounts_and_cfl[2]
        balance = abs(values[2] + values[4])
        assert np.isfinite(values).all() and cfl <= .5 and drift <= 1e-12
        assert balance <= 1e-5 * max(values[0], values[1], abs(values[4]), 1e-6)
        velocities.append(np.asarray(cv.u[entrance, 2:-2, :, cv.tau]))
        pressures.append(np.asarray(cv.psi[west + (cv.tau,)]))
        flows.append(values)
        report["samples"].append(dict(step=index + 1, CFL=float(cfl), inventory_relative_drift=float(drift),
            storage_balance_residual_sv=float(balance)))
        if (index + 1) % 16 == 0:
            save()
    if device == "gpu":
        stats = jax.devices("gpu")[0].memory_stats()
        report["peak_active_gpu_bytes"] = stats["peak_bytes_in_use"]
        assert report["peak_active_gpu_bytes"] <= spec["budget"]["maximum_active_GPU_bytes"]
    report["transport_fields"] = snapshot(directory, "transport-fields", dict(face_area=face_area,
        west_surface_area=west_surface_area, velocity=np.asarray(velocities), pressure=np.asarray(pressures),
        flow=np.asarray(flows), gravity=settings.grav, dt_seconds=settings.dt_mom))
    report.update(status="measured", stage="complete")


def main():
    archive_root = Path(sys.argv[1]).resolve()
    spec_path, directory = (Path(value).resolve() for value in sys.argv[2:])
    spec = json.loads(spec_path.read_text())
    directory.mkdir(exist_ok=False)
    report = dict(status="running", stage="runtime", producer=ref(__file__), specification=ref(spec_path),
        coupled_steps=0, prescribed_steps=0, pressure_evaluations=0, AD_calls=0, optimization_calls=0)
    started = time.monotonic()

    def save():
        report["seconds"] = time.monotonic() - started
        pending = directory / "result.tmp"
        pending.write_text(json.dumps(report, indent=2) + "\n")
        pending.replace(directory / "result.json")

    try:
        run(archive_root, spec, report, save, directory)
    except Exception as error:
        report.update(status="failed", error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
