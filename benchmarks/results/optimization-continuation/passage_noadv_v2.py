"""Bounded prescribed-pressure-density passage momentum diagnostic."""

import gc
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
    XLA_PYTHON_CLIENT_MEM_FRACTION="0.65",
    XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from benchmarks.ad_demos import passage_response
from benchmarks.ad_demos.provenance import collect
from passage_prescribed_density_runtime_v1 import FIELD, checked, ref, setup_factory, pressure_variants

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "passage-noadv-v2-specification.json"
SPEC = json.loads(SPEC_PATH.read_text())
DIRECTORY = ROOT / "passage-noadv-v2-gpu"
DIRECTORY.mkdir(exist_ok=False)
STARTED = time.perf_counter()
REPORT = dict(status="running", stage="source_admission", producer=ref(__file__), specification=ref(SPEC_PATH),
    provenance=collect(dict(setup="passage_noadv_v2"), source_directory=DIRECTORY / "sources"),
    checks=[], runs=[], coupled_reference_steps=0, prescribed_density_steps=0, ordinary_steps=0,
    standalone_pressure_evaluations=0, AD_calls=0, optimization_calls=0,
    physical_adoption=False, completed_matrix_case=False)

REPORT.update(platform_baseline_steps=0, platform_controls=[])

def save():
    REPORT["seconds"] = time.perf_counter() - STARTED
    (DIRECTORY / "result.json").write_text(json.dumps(REPORT, indent=2) + "\n")


def check(name, passed, detail, *, prerequisite=True):
    REPORT["checks"].append(dict(name=name, passed=bool(passed), detail=detail, prerequisite=prerequisite))
    save()
    if prerequisite:
        assert passed, name


def host(value):
    copied = jax.device_put(value, device=jax.devices("gpu")[0], may_alias=False)
    return np.array(np.asarray(copied), copy=True)


def same_bits(left, right):
    left, right = np.asarray(left), np.asarray(right)
    return left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()


def snapshot(label, variables):
    path = DIRECTORY / (label + ".npz")
    assert not path.exists()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, value in variables.items():
            with archive.open(name + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, host(value), allow_pickle=False)
    return ref(path)


def arrays(label, **values):
    path = DIRECTORY / (label + ".npz")
    assert not path.exists()
    np.savez_compressed(path, **values)
    return ref(path)


def raw_pressure(module, model, label):
    update, forcing = module.prepare_forcing(model.state)
    REPORT["standalone_pressure_evaluations"] += 1
    assert REPORT["standalone_pressure_evaluations"] <= SPEC["budget"]["standalone_initial_pressure_evaluations"]
    values = {name: host(getattr(update, name)) for name in ("p_hydro", "du", "dv")}
    values["forcing"] = host(forcing)
    return values, arrays(label, **values)


def increment_steps(kind):
    REPORT["ordinary_steps"] += 1
    REPORT[kind] += 1
    assert REPORT["ordinary_steps"] <= SPEC["budget"]["maximum_ordinary_steps"]
    assert REPORT["platform_baseline_steps"] <= 384
    assert REPORT["coupled_reference_steps"] <= 2 and REPORT["prescribed_density_steps"] <= 384


def flow(carry, horizontal, previous):
    return host(passage_response.diagnostics(carry.variables, refinement=horizontal,
        dt_seconds=75, previous_pressure=previous))


def memory(label):
    stats = jax.devices("gpu")[0].memory_stats()
    REPORT.setdefault("memory", []).append(dict(stage=label, statistics=stats))
    save()
    assert stats["peak_bytes_in_use"] <= SPEC["budget"]["maximum_active_GPU_bytes"]



def install_no_advection():
    import ast, copy, importlib
    momentum = importlib.import_module("veros.core.momentum")
    source = Path(momentum.__file__)
    tree = ast.parse(source.read_text())
    original = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "momentum_advection")
    variant = copy.deepcopy(original)
    index = next(i for i, n in enumerate(variant.body) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == "du" for t in n.targets))
    additions = ast.parse("vs.du_adv = 0.0 * vs.du_adv\nvs.dv_adv = 0.0 * vs.dv_adv").body
    variant.body[index:index] = additions
    restored = copy.deepcopy(variant)
    del restored.body[index:index + 2]
    assert ast.dump(restored) == ast.dump(original)
    module = ast.fix_missing_locations(ast.Module(body=[variant], type_ignores=[]))
    path = DIRECTORY / "no_advection_momentum.py"
    path.write_text(ast.unparse(module) + "\n")
    namespace = dict(vars(momentum))
    exec(compile(module, str(path), "exec"), namespace)
    return momentum, momentum.momentum_advection, namespace["momentum_advection"], dict(original=ref(source), variant=ref(path), added_statements=["vs.du_adv = 0.0 * vs.du_adv", "vs.dv_adv = 0.0 * vs.dv_adv"], restored_AST_identical=True, scope="Zero both momentum-advection contributions immediately before their existing du/dv accumulation. All other momentum expressions remain. No production module file changes.")

save()
try:
    checked(SPEC["proposal"])
    compatibility = json.loads(checked(SPEC["source_compatibility"]).read_text())
    for item in compatibility["current_sources"]:
        checked(item)
    for item in SPEC["source_dependencies"]:
        checked(item)
    parent = json.loads(checked(SPEC["coupled_report"]).read_text())
    assert parent["status"] == "measured"
    runtime_parity = {key: REPORT["provenance"][key] == parent["provenance"][key]
        for key in ("versions", "runtime", "python", "executable", "devices", "native_extensions")}
    check("exact prior numerical runtime and extension identity", all(runtime_parity.values()), runtime_parity)
    check("declared current operating system platform", REPORT["provenance"]["platform"] == SPEC["execution_platform"], dict(current=REPORT["provenance"]["platform"], previous=parent["provenance"]["platform"]))
    verified_numerical_sources = []
    for name, digest in parent["provenance"]["source_sha256"].items():
        if name.startswith("veros/") or name in ("benchmarks/ad_demos/passage_response.py", "benchmarks/ad_demos/passage_pressure.py"):
            assert ref(name)["sha256"] == digest or name in compatibility["changed_numerical_sources"], name
            verified_numerical_sources.append(name)
    REPORT["unchanged_prior_numerical_sources"] = verified_numerical_sources
    simulation, setup_audit = setup_factory(DIRECTORY, SPEC)
    module, coupled_pressure, prescribed_pressure, pressure_audit = pressure_variants(DIRECTORY, SPEC)
    REPORT.update(setup_transform=setup_audit, pressure_transform=pressure_audit)
    save()
    momentum_module, native_advection, zero_advection, advection_audit = install_no_advection()
    REPORT["momentum_advection_transform"] = advection_audit
    REPORT["source_compatibility"] = SPEC["source_compatibility"]
    for horizontal in (2, 4):
        momentum_module.momentum_advection = native_advection
        REPORT["stage"] = f"h{horizontal}_initial_admission"
        module.prepare_forcing = coupled_pressure
        previous_row = next(row for row in parent["runs"] if row["horizontal_refinement"] == horizontal)
        model = simulation(refinement=horizontal, vertical_refinement=2, time_refinement=4)
        vs, settings = model.state.variables, model.state.settings
        check("declared fixed coefficient momentum scope", not settings.enable_tke and not settings.enable_eke
            and not settings.enable_idemix and settings.kappaM_0 == .001 and settings.kappaH_0 == .0001
            and settings.dt_tracer == settings.dt_mom == 75 and not settings.enable_streamfunction
            and settings.eq_of_state_type == 1 and not settings.enable_neutral_diffusion
            and not settings.enable_skew_diffusion and not settings.enable_momentum_sources
            and not settings.coord_degree and not settings.enable_conserve_energy
            and not np.any(host(vs.coriolis_t)) and not np.any(host(vs.surface_taux))
            and not np.any(host(vs.surface_tauy)) and not any(np.any(host(getattr(vs, name))) for name in ("u", "v", "w")),
            dict(horizontal_refinement=horizontal, settings=dict(settings.items())))
        with np.load(checked(previous_row["initial"])) as archive:
            original_fields = list(archive.files)
            check("exact original initialization field set", set(vs.fields()) == set(original_fields) | {FIELD},
                dict(original=len(original_fields), new=len(vs.fields())))
            parity = [dict(field=name, bitwise=bool(same_bits(host(getattr(vs, name)), archive[name]))) for name in original_fields]
            check("all original initial fields bitwise", all(row["bitwise"] for row in parity), parity)
            with vs.unlock():
                for name in original_fields:
                    setattr(vs, name, jnp.asarray(archive[name]))
        density = jax.device_put(vs.rho[..., vs.tau], device=jax.devices("gpu")[0], may_alias=False)
        with vs.unlock():
            setattr(vs, FIELD, density)
        density_host = host(density)
        density_hash = hashlib.sha256(density_host.tobytes()).hexdigest()
        check("independent initial pressure-density values", same_bits(density_host, host(vs.rho[..., vs.tau])), density_hash)
        check("zero initial momentum tendencies", not np.any(host(vs.du)) and not np.any(host(vs.dv)), True)
        initial_ref = snapshot(f"h{horizontal}-initial", vs)
        prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
        initial = prepared.pack(model.state)
        initial_pressure = initial.variables.psi[..., initial.variables.tau]
        coupled_raw, coupled_raw_ref = raw_pressure(module, model, f"h{horizontal}-coupled-initial-pressure")
        with np.load(checked(previous_row["hydrostatic"])) as archive:
            raw_parity = {name: bool(same_bits(coupled_raw[name], archive[name])) for name in coupled_raw}
        check("coupled raw pressure equals archived force arrays", all(raw_parity.values()), raw_parity)
        coupled_first, _ = prepared.step(initial)
        prepared.check_status(coupled_first)
        increment_steps("coupled_reference_steps")
        coupled_first_ref = snapshot(f"h{horizontal}-coupled-first", coupled_first.variables)
        coupled_flow = flow(coupled_first, horizontal, initial_pressure)
        check("fresh coupled first-step transport replays archived sample", same_bits(coupled_flow, np.asarray(previous_row["samples"][0]["flow_sv"])), coupled_flow.tolist())
        # This fresh reference supplies arrays absent from the historical report.
        del coupled_first, prepared
        jax.clear_caches()
        gc.collect()
        module.prepare_forcing = prescribed_pressure
        prescribed_raw, prescribed_raw_ref = raw_pressure(module, model, f"h{horizontal}-prescribed-initial-pressure")
        pressure_parity = {name: bool(same_bits(prescribed_raw[name], coupled_raw[name])) for name in prescribed_raw}
        check("prescribed initial forces replay coupled and archived arrays", all(pressure_parity.values()), pressure_parity)
        with np.load(checked(coupled_first_ref)) as archive:
            fixed_pressure_host = archive["p_hydro"].copy()
            native_b_u = archive["du"][..., int(archive["taum1"])].astype(np.longdouble)
            native_b_v = archive["dv"][..., int(archive["taum1"])].astype(np.longdouble)
        fixed_pressure_hash = hashlib.sha256(fixed_pressure_host.tobytes()).hexdigest()
        # The changed host kernel requires an unchanged-physics full trajectory control.
        original_prescribed = json.loads(checked(SPEC["advection_baseline_report"]).read_text())
        prior = next(item for item in original_prescribed["runs"] if item["horizontal_refinement"] == horizontal)
        baseline_prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
        baseline = baseline_prepared.pack(model.state)
        control = dict(horizontal_refinement=horizontal, expected_velocity_archive=prior["work_velocity_archive"], samples=[])
        REPORT["platform_controls"].append(control)
        replay_path = DIRECTORY / f"h{horizontal}-platform-replay-velocities.npz"
        with np.load(checked(prior["work_velocity_archive"]), allow_pickle=False) as expected, zipfile.ZipFile(replay_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as destination:
            for index in range(192):
                baseline, _ = baseline_prepared.step(baseline)
                baseline_prepared.check_status(baseline)
                increment_steps("platform_baseline_steps")
                hashes = {}
                for name in ("u", "v"):
                    actual = host(getattr(baseline.variables, name)[..., baseline.variables.tau])
                    target = expected[f"{name}-{index:03d}"]
                    assert same_bits(actual, target), f"platform replay h{horizontal} step{index+1} {name}"
                    hashes[name] = hashlib.sha256(actual.tobytes()).hexdigest()
                    with destination.open(f"{name}-{index:03d}.npy", "w", force_zip64=True) as stream:
                        np.lib.format.write_array(stream, actual, allow_pickle=False)
                control["samples"].append(dict(step=index+1, velocity_sha256=hashes, original_bits_equal=True))
                if (index + 1) % 16 == 0:
                    save()
        control["velocity_archive"] = ref(replay_path)
        control["endpoint"] = snapshot(f"h{horizontal}-platform-replay-endpoint", baseline.variables)
        with np.load(checked(prior["endpoint"]), allow_pickle=False) as expected:
            assert set(expected.files) == set(baseline.variables.fields())
            assert all(same_bits(host(getattr(baseline.variables, name)), expected[name]) for name in expected.files), "full platform endpoint replay"
        control["full_endpoint_bits_equal"] = True
        memory(f"h{horizontal}_platform_replay_complete")
        del baseline_prepared, baseline
        jax.clear_caches()
        gc.collect()
        momentum_module.momentum_advection = zero_advection
        prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
        carry = prepared.pack(model.state)
        row = dict(horizontal_refinement=horizontal, vertical_refinement=2, dt_seconds=75,
            settings=dict(settings.items()), initial=initial_ref, coupled_reference_first=coupled_first_ref,
            coupled_initial_pressure=coupled_raw_ref, prescribed_initial_pressure=prescribed_raw_ref,
            external_density_sha256=density_hash, fixed_pressure_sha256=fixed_pressure_hash,
            original_coupled_row=previous_row, first_step_momentum_fields=SPEC["first_step_momentum_fields"], samples=[])
        REPORT["runs"].append(row)
        volume_t = host(vs.area_t[2:-2, 2:-2, None] * vs.dzt * vs.hfacT[2:-2, 2:-2])
        initial_inventory = np.asarray([np.sum(host(getattr(vs, name)[2:-2, 2:-2, :, vs.tau]) * volume_t) for name in ("temp", "salt")])
        row["initial_inventory"] = initial_inventory.tolist()
        volume_u = host(vs.area_u[..., None] * vs.dzt * vs.hfacU).astype(np.longdouble)
        volume_v = host(vs.area_v[..., None] * vs.dzt * vs.hfacV).astype(np.longdouble)
        b_u, b_v = native_b_u, native_b_v
        row["body_force_work_source"] = "Fresh coupled native first-step du/dv input-history slot; zero initial momentum and no wind/Coriolis."
        row["body_force_work_inputs"] = arrays(f"h{horizontal}-external-work-inputs", b_u=b_u, b_v=b_v,
            volume_u=volume_u, volume_v=volume_v, initial_density=density_host)
        work = np.longdouble(0)

        @jax.jit
        def metrics(current):
            cv = current.variables
            inventory = jnp.stack([jnp.sum(getattr(cv, name)[2:-2, 2:-2, :, cv.tau] * jnp.asarray(volume_t)) for name in ("temp", "salt")])
            u = jnp.max(abs(cv.u[2:-2, 2:-2, :, cv.tau]) / cv.dxt[2:-2, None, None])
            v = jnp.max(abs(cv.v[2:-2, 2:-2, :, cv.tau]) / cv.dyt[None, 2:-2, None])
            wet = cv.maskW[2:-2, 2:-2]
            dz = cv.dzt * jnp.where(wet, cv.hfacT[2:-2, 2:-2], 1)
            w = jnp.max(abs(cv.w[2:-2, 2:-2, :, cv.tau]) * wet / dz)
            return jnp.concatenate((inventory, jnp.asarray([jnp.maximum(jnp.maximum(u, v), w) * 75, jnp.maximum(jnp.max(abs(cv.du_adv)), jnp.max(abs(cv.dv_adv)))])))

        velocity_path = DIRECTORY / f"h{horizontal}-work-velocities.npz"
        assert not velocity_path.exists()
        with zipfile.ZipFile(velocity_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as work_archive:
            for index in range(192):
                cv = carry.variables
                check_density = host(getattr(cv, FIELD))
                assert same_bits(check_density, density_host), "prescribed density changed before pressure input"
                input_hash = hashlib.sha256(check_density.tobytes()).hexdigest()
                assert input_hash == density_hash
                old_u, old_v = (host(getattr(cv, name)[..., cv.tau]).astype(np.longdouble) for name in ("u", "v"))
                previous_pressure = cv.psi[..., cv.tau]
                carry, _ = prepared.step(carry)
                prepared.check_status(carry)
                increment_steps("prescribed_density_steps")
                output_pressure = host(carry.variables.p_hydro)
                assert same_bits(output_pressure, fixed_pressure_host), "prescribed p_hydro changed"
                if index == 0:
                    first_ref = snapshot(f"h{horizontal}-prescribed-first", carry.variables)
                    with np.load(checked(coupled_first_ref)) as archive:
                        first_parity = {name: bool(same_bits(host(getattr(carry.variables, name)), archive[name]))
                            for name in SPEC["first_step_momentum_fields"]}
                    row["prescribed_first"] = first_ref
                    row["first_step_bitwise_parity"] = first_parity
                    check("all declared first-step momentum and force fields bitwise", all(first_parity.values()), first_parity)
                numbers = host(metrics(carry))
                values = flow(carry, horizontal, previous_pressure)
                if index == 0:
                    check("prescribed first-step transport bitwise", same_bits(values, coupled_flow), values.tolist())
                assert numbers[3] == 0, "momentum advection contribution not zero"
                drift = abs(numbers[:2] / initial_inventory - 1)
                assert np.isfinite(numbers).all() and np.isfinite(values).all() and numbers[2] <= .5
                assert same_bits(host(getattr(carry.variables, FIELD)), density_host)
                assert np.max(drift) <= 1e-12
                balance = float(abs(values[2] + values[4]))
                assert balance <= 1e-5 * max(values[0], values[1], abs(values[4]), 1e-6)
                new_native = {name: host(getattr(carry.variables, name)[..., carry.variables.tau]) for name in ("u", "v")}
                new_u, new_v = (new_native[name].astype(np.longdouble) for name in ("u", "v"))
                for name, value in new_native.items():
                    with work_archive.open(f"{name}-{index:03d}.npy", "w", force_zip64=True) as stream:
                        np.lib.format.write_array(stream, value, allow_pickle=False)
                body_weight = np.longdouble(str(1.5 + settings.AB_eps)) if index == 0 else np.longdouble(1)
                increment = np.longdouble(str(settings.rho_0)) * 75 * body_weight * (
                    np.sum(volume_u * (old_u + new_u) / 2 * b_u) + np.sum(volume_v * (old_v + new_v) / 2 * b_v))
                assert np.isfinite(increment)
                work += increment
                rho_gap = float(np.max(abs(host(carry.variables.rho[..., carry.variables.tau]) - density_host)))
                row["samples"].append(dict(step=index + 1, input_density_sha256=input_hash,
                    output_fixed_pressure_sha256=hashlib.sha256(output_pressure.tobytes()).hexdigest(),
                    flow_sv=values.tolist(), CFL=float(numbers[2]), maximum_momentum_advection_abs=float(numbers[3]), inventory_relative_drift=drift.tolist(),
                    storage_balance_residual_sv=balance, midpoint_external_body_force_work_increment_J=float(increment),
                    cumulative_external_body_force_work_J=float(work), native_tracer_density_vs_external_max_abs_kg_m3=rho_gap))
                if (index + 1) % 16 == 0:
                    save()
        row["work_velocity_archive"] = ref(velocity_path)
        row.update(endpoint=snapshot(f"h{horizontal}-endpoint", carry.variables), flow_sv=row["samples"][-1]["flow_sv"],
            external_body_force_work_J=float(work), work_convention=SPEC["external_work_convention"])
        memory(f"h{horizontal}_complete")
        del model, vs, prepared, initial, carry, metrics, density, volume_t, volume_u, volume_v
        jax.clear_caches()
        gc.collect()
    module.prepare_forcing = coupled_pressure
    momentum_module.momentum_advection = native_advection
    left, right = (np.asarray(row["flow_sv"])[[0, 1, 3]] for row in REPORT["runs"])
    error = abs((left - right) / right)
    passed = bool(np.all(error <= .1))
    check("zero-advection prescribed-density separate E/W/paired spatial screen", passed,
        dict(relative_errors=error.tolist(), threshold=.1), prerequisite=False)
    REPORT.update(status="measured", stage="complete", prescribed_density_relative_errors=error.tolist(),
        prescribed_density_ten_percent_screen=passed, original_coupled_transport_gate_passes=False,
        decision="Interpret only the zero-momentum-advection externally prescribed density diagnostic; compare with the original prescribed-density32%failure. Retain every original coupled transport/rest/refinement failure. No physical, energetic, continuum, optimizer or original matrix adoption.",
        scope="Two four-hour prescribed-density momentum/free-surface diagnostic responses with both momentum-advection contributions explicitly zeroed. All other momentum, tracer, pressure, forcing, grids and timesteps retained. Native T/S evolve and can disagree with the external pressure density. The signed midpoint body-force work is an explicitly defined diagnostic, not a closed energy budget.")
except Exception as error:
    REPORT.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(),
        decision="Stop at the failed prerequisite. Preserve all sources, first-step controls, partial trajectories and unchanged scientific criteria.")
finally:
    REPORT["work_velocity_archives"] = [ref(path) for path in DIRECTORY.glob("h*-work-velocities.npz")]
    save()
print(json.dumps(dict(status=REPORT["status"], stage=REPORT["stage"], seconds=REPORT["seconds"])), flush=True)
