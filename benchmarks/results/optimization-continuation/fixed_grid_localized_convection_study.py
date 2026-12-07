"""Localize the preserved frozen-convection grid discrepancy in time."""

import ast
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import time
import traceback
import zipfile

os.environ.update(
    JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
    XLA_PYTHON_CLIENT_MEM_FRACTION="0.65",
    XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1",
)
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.ad_demos import fixed_grid
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean


root = Path(__file__).resolve().parent
spec_path = root / "fixed-grid-localized-convection-study-specification.json"
spec = json.loads(spec_path.read_text())
directory = root / "fixed-grid-localized-convection-study-gpu"
directory.mkdir(exist_ok=False)
output = directory / "result.json"
started = time.perf_counter()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


report = dict(status="running", stage="source_and_input_compatibility", producer=ref(__file__),
              specification=ref(spec_path), checks=[], daily=[], geometry={}, daily_arrays=[], memory=[],
              ordinary_step_calls=0, tangent_product_calls=0, tangent_primal_step_calls=0,
              observation_JVP_calls=0, geometry_JVP_calls=0, adjoint_calls=0,
              first_provisional_discrepancy=None, diagnostic_interpretation_admitted=False,
              original_grid_admission_passes=False, physical_change_adopted=False, optimized=False)


def artifact_bytes():
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def save():
    report["seconds"] = time.perf_counter() - started
    report["artifact_bytes"] = artifact_bytes()
    assert report["artifact_bytes"] <= spec["budget"]["maximum_artifact_bytes"]
    write_result(output, report)


def check(name, condition, detail):
    report["checks"].append(dict(name=name, passed=bool(condition), detail=detail))
    save()
    assert condition, name


def host(value):
    return np.array(np.asarray(jax.device_put(value, device=jax.devices("gpu")[0], may_alias=False)), copy=True)


def array_archive(name, values):
    path = directory / (name + ".npz")
    assert not path.exists()
    items = [(key, value) for key, value in values.items() if value.dtype != jax.dtypes.float0]
    # DEFLATE may add a little overhead to incompressible inputs. Admit the
    # uncompressed payload and a conservative per-field archive allowance.
    upper_bound = sum(value.size * value.dtype.itemsize + 4096 for _, value in items)
    assert artifact_bytes() + upper_bound <= spec["budget"]["maximum_artifact_bytes"]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for key, value in items:
            with archive.open(key + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, host(value), allow_pickle=False)
    assert artifact_bytes() <= spec["budget"]["maximum_artifact_bytes"]
    return ref(path)


def full_carry(name, carry):
    return array_archive(name, dict(carry.variables.items()))


def memory(stage):
    jax.effects_barrier()
    statistics = jax.devices("gpu")[0].memory_stats()
    report["memory"].append(dict(stage=stage, statistics=statistics))
    save()
    assert statistics["peak_bytes_in_use"] <= spec["budget"]["maximum_active_GPU_bytes"]


def compare_fields(label, carry, record):
    results = []
    with np.load(checked(record)) as archive:
        check(label + " complete native field set", set(archive.files) == set(carry.variables.fields()),
              dict(saved_fields=len(archive.files), current_fields=len(carry.variables.fields())))
        for name in archive.files:
            equal = np.array_equal(host(getattr(carry.variables, name)), archive[name])
            results.append(dict(field=name, bitwise=bool(equal)))
    check(label + " all121 native fields bitwise", len(results) == 121 and all(row["bitwise"] for row in results), results)
    return results


save()
try:
    parent = json.loads(checked(spec["parent"]).read_text())
    conditional = json.loads(checked(spec["conditional"]).read_text())
    activity = json.loads(checked(spec["activity"]).read_text())
    assert parent["status"] == "failed" and conditional["status"] == activity["status"] == "measured"
    assert not conditional["isolated_convective_schedule_sufficient"]
    for item in spec["saved_diagnoses"]:
        assert json.loads(checked(item).read_text())["status"] == "measured"
    original_sources = parent["provenance"]["source_sha256"]
    original_source_differences = [dict(path=name, expected_sha256=digest, current=ref(name))
                                   for name, digest in original_sources.items() if ref(name)["sha256"] != digest]
    check("all139 original source hashes unchanged", len(original_sources) == 139
          and not original_source_differences,
          dict(original_source_count=len(original_sources), source_differences=original_source_differences))
    parent_spec = json.loads(checked(parent["specification"]).read_text())
    reference = json.loads(checked(parent_spec["reference"]).read_text())
    one_day = json.loads(checked(reference["parent"]).read_text())
    native = json.loads(checked(one_day["parent"]).read_text())
    config = dict(parent["config"], artifact_directory=str(directory))
    provenance = collect(config, source_directory=directory / "sources")
    current_sources = provenance["source_sha256"]
    extensions = {name: digest for name, digest in current_sources.items() if name not in original_sources}
    check("current source manifest compatibility", all(current_sources[name] == digest for name, digest in original_sources.items())
          and extensions == spec["manifest_extensions"], dict(original_common_hashes_identical=True,
                                                             manifest_extensions=extensions))
    report.update(config=config, provenance=provenance)
    report["stage"] = "setup_and_frozen_schedule"
    save()
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    with np.load(checked(native["reference_state"])) as archive:
        base = ocean.prepared.replace_variables(ocean.initial, **{name: jnp.asarray(archive[name]) for name in archive.files})
    fixed_grid.fixed_salinity_conductance(ocean.sim, float(base.variables.dzt[-1]))
    settings = ocean.sim.state.settings
    check("original numerical settings identical", dict(settings.items()) == parent["settings"], dict(settings.items()))
    baseline_initial_iteration, baseline_initial_time = int(base.variables.itt), float(base.variables.time)
    with np.load(checked(spec["frozen_schedule"])) as archive:
        masks = archive["masks"]
        times, slots = archive["pre_step_time"], archive["pre_step_tau"]
    check("frozen input schedule and clock", baseline_initial_iteration == 0 and baseline_initial_time == 0
          and masks.shape == (30, 94, 44, 15) and masks.dtype == bool
          and np.array_equal(times, np.arange(30) * settings.dt_tracer)
          and np.array_equal(slots, [1, 2, 0] * 10), dict(shape=list(masks.shape), slots=slots.tolist()))
    module = importlib.import_module("veros.core.tke")
    original_tree = ast.parse(Path(module.__file__).read_text())
    original = next(node for node in original_tree.body if isinstance(node, ast.FunctionDef) and node.name == "set_tke_diffusivities")
    override_source = checked(spec["frozen_override"]).read_text()
    override_tree = ast.parse(override_source)
    changed = override_tree.body[0]
    predicates = [node for node in ast.walk(changed) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Attribute) and node.func.attr == "where"]
    assert len(predicates) == 1
    assert ast.dump(predicates[0].args[0]) == ast.dump(ast.parse(
        "baseline_convective_masks[vs.itt - baseline_initial_iteration]", mode="eval").body)
    predicates[0].args[0] = ast.parse("vs.Nsqr[..., vs.tau] < 0.0", mode="eval").body
    check("frozen override restores exact original AST", ast.dump(changed) == ast.dump(original), True)
    override_path = directory / "prescribed_convection_routine.py"
    override_path.write_text(override_source)
    namespace = dict(vars(module), baseline_convective_masks=jnp.asarray(masks),
                     baseline_initial_iteration=baseline_initial_iteration)
    exec(compile(override_source, str(override_path), "exec"), namespace)
    module.set_tke_diffusivities = namespace["set_tke_diffusivities"]
    report["runtime_override"] = dict(override=ref(override_path), original=ref(module.__file__),
                                      schedule=spec["frozen_schedule"], physical_model_changed_for_diagnostic=True)
    jax.clear_caches()
    gc.collect()
    prepared = ocean.sim.prepare_integrator(record_diagnostics=(), checkpoint=True)
    regions = fixed_grid.regional_areas(base.variables, settings, parent_spec["regions_degrees"])
    edges = jnp.asarray(parent_spec["depth_edges_m"])
    target = np.asarray(next(row for row in reference["samples"] if row["day"] == 30)["profiles"])
    scale = np.asarray([0.05, 0.02])[:, None, None]
    observe = jax.jit(lambda carry: fixed_grid.observe(carry, regions, edges))
    move = jax.jit(lambda coordinate: prepared.with_vertical_grid(
        base, widths=fixed_grid.vertical_widths(base.variables.dzt, coordinate)))
    tangent_step = jax.jit(lambda c, dc: jax.jvp(lambda state: prepared.step(state)[0], (c,), (dc,)))

    @jax.jit
    def cfl(carry):
        vs = carry.variables
        u = jnp.max(abs(vs.u[2:-2, 2:-2, :, vs.tau]) * vs.maskU[2:-2, 2:-2]
                    / (vs.cost[None, 2:-2, None] * vs.dxt[2:-2, None, None]))
        v = jnp.max(abs(vs.v[2:-2, 2:-2, :, vs.tau]) * vs.maskV[2:-2, 2:-2] / vs.dyt[None, 2:-2, None])
        width = vs.dzt * jnp.where(vs.maskT[2:-2, 2:-2], vs.hfacT[2:-2, 2:-2], 1)
        w = jnp.max(abs(vs.w[2:-2, 2:-2, :, vs.tau]) * vs.maskW[2:-2, 2:-2] / width)
        return jnp.stack((jnp.maximum(u, v), w)) * settings.dt_tracer

    point, epsilon = spec["coordinate"], spec["epsilon"]
    coordinates = dict(baseline=point, plus=point + epsilon, minus=point - epsilon)
    carries = {label: move(jnp.asarray(coordinate, dtype=jnp.float64)) for label, coordinate in coordinates.items()}
    # Preserve the prior experiment's JVP initialization and separate ordinary
    # primal advancement. The JVP-returned timestep primal is never propagated.
    tangent_carry, direction = jax.jvp(move, (jnp.asarray(point),), (jnp.asarray(1.),))
    report["geometry_JVP_calls"] = 1
    for label, carry in carries.items():
        prepared.check_status(carry)
        geometry = {name: getattr(carry.variables, name) for name in spec["geometry_fields"]}
        geometry.update(regions=regions, depth_edges=edges)
        report["geometry"][label] = array_archive(label + "-geometry", geometry)
    maximum_cfl = {label: np.zeros(2) for label in (*carries, "tangent_primal")}
    report["stage"] = "localized_paths_provisional"
    save()
    for index in range(30):
        for label in ("baseline", "plus", "minus"):
            carry = carries[label]
            assert int(carry.variables.itt) == baseline_initial_iteration + index
            assert float(carry.variables.time) == baseline_initial_time + index * settings.dt_tracer
            incoming = dict(input_temp=carry.variables.temp[..., carry.variables.tau],
                            input_salt=carry.variables.salt[..., carry.variables.tau],
                            input_Nsqr=carry.variables.Nsqr[..., carry.variables.tau],
                            input_K_33=carry.variables.K_33,
                            pre_step_tau=carry.variables.tau, pre_step_time=carry.variables.time,
                            pre_step_iteration=carry.variables.itt)
            carry, _ = prepared.step(carry)
            carries[label] = carry
            report["ordinary_step_calls"] += 1
            assert report["ordinary_step_calls"] <= spec["budget"]["ordinary_trajectory_steps"]
            prepared.check_status(carry)
            incoming.update(output_K_33=carry.variables.K_33, output_K_iso=carry.variables.K_iso)
            archive = array_archive(f"{label}-step-{index + 1:02d}", incoming)
            report["daily_arrays"].append(dict(label=label, step_number=index + 1, arrays=archive,
                                               phase="Incoming tau T/S/Nsqr and old K33; output K33/Kiso belong to this step."))
            numbers = host(cfl(carry))
            assert np.isfinite(numbers).all() and np.max(numbers) <= .5, (label, index, numbers)
            maximum_cfl[label] = np.maximum(maximum_cfl[label], numbers)
        _, direction = tangent_step(tangent_carry, direction)
        report["tangent_product_calls"] += 1
        tangent_carry, _ = prepared.step(tangent_carry)
        report["tangent_primal_step_calls"] += 1
        assert report["tangent_product_calls"] <= spec["budget"]["tangent_product_steps"]
        assert report["tangent_primal_step_calls"] <= spec["budget"]["separate_tangent_primal_steps"]
        prepared.check_status(tangent_carry)
        tangent_values, profile_tangent = jax.jvp(observe, (tangent_carry,), (direction,))
        report["observation_JVP_calls"] += 1
        profiles = {label: host(observe(carry)) for label, carry in carries.items()}
        tangent_values, profile_tangent = host(tangent_values), host(profile_tangent)
        assert all(np.isfinite(value).all() for value in (*profiles.values(), tangent_values, profile_tangent))
        check(f"day{index + 1} ordinary/tangent observation primal bitwise",
              np.array_equal(profiles["baseline"], tangent_values), True)
        numbers = host(cfl(tangent_carry))
        assert np.isfinite(numbers).all() and np.max(numbers) <= .5
        maximum_cfl["tangent_primal"] = np.maximum(maximum_cfl["tangent_primal"], numbers)
        difference = (profiles["plus"] - profiles["minus"]) / (2 * epsilon)
        errors = np.linalg.norm((difference - profile_tangent) / scale, axis=2)
        norms = np.linalg.norm(profile_tangent / scale, axis=2)
        groups = errors <= spec["FD_atol"] + spec["FD_rtol"] * norms
        report["daily"].append(dict(day=index + 1, profiles={label: value.tolist() for label, value in profiles.items()},
                                    tangent=profile_tangent.tolist(), group_errors=errors.tolist(),
                                    group_norms=norms.tolist(), groups_pass=groups.tolist(),
                                    provisional_until_terminal_parity=True))
        if report["first_provisional_discrepancy"] is None and not groups.all():
            captured = {label: full_carry(f"first-discrepancy-{index + 1}-{label}", carry)
                        for label, carry in carries.items()}
            captured["baseline_tangent"] = full_carry(f"first-discrepancy-{index + 1}-tangent", direction)
            report["first_provisional_discrepancy"] = dict(day=index + 1, groups_pass=groups.tolist(),
                                                            full_carries=captured,
                                                            tangent_scope="All floating carry tangents; integer float0 leaves omitted.")
        if index in (0, 14, 29):
            memory(f"day{index + 1}")
        save()

    report["stage"] = "mandatory_terminal_parity"
    save()
    ordinary_record = next(row for row in parent["evaluations"] if row.get("label") == "admission-ordinary")
    original_audit = parent["derivative_audits"][0]
    report["baseline_native_replay"] = compare_fields("baseline", carries["baseline"], ordinary_record["state"])
    report["tangent_primal_native_replay"] = compare_fields("canonical tangent primal", tangent_carry, original_audit["tangent_state"])
    check("terminal full profile tangent bitwise", np.array_equal(profile_tangent, original_audit["profile_tangent"]),
          float(np.max(abs(profile_tangent - np.asarray(original_audit["profile_tangent"])))))
    check("baseline profiles bitwise", np.array_equal(profiles["baseline"], ordinary_record["profiles"]), True)
    for label in ("plus", "minus"):
        previous = next(row for row in conditional["trajectories"]
                        if abs(row["coordinate"] - coordinates[label]) < 1e-14)
        check(label + " endpoint frozen-response profiles bitwise", np.array_equal(profiles[label], previous["profiles"]), True)
    scalar_fd = float((np.mean(((profiles["plus"] - target) / scale)**2)
                       - np.mean(((profiles["minus"] - target) / scale)**2)) / (2 * epsilon))
    scalar_jvp = float(np.mean(2 * (profiles["baseline"] - target) * profile_tangent / scale**2))
    previous_fd = next(row for row in conditional["FD"] if row["epsilon"] == epsilon)
    scalar_pass = bool(np.isclose(scalar_fd, scalar_jvp, rtol=spec["FD_rtol"], atol=spec["FD_atol"]))
    check("original frozen finite-difference outcomes retained",
          np.array_equal(groups, previous_fd["groups_pass"]) and scalar_pass == previous_fd["scalar_pass"]
          and scalar_fd == previous_fd["scalar_FD"] and scalar_jvp == previous_fd["scalar_JVP"],
          dict(scalar_FD=scalar_fd, scalar_JVP=scalar_jvp, scalar_pass=scalar_pass, groups_pass=groups.tolist()))
    check("bounded operation counts", report["ordinary_step_calls"] == 90
          and report["tangent_product_calls"] == report["tangent_primal_step_calls"] == 30
          and report["observation_JVP_calls"] == 30 and report["geometry_JVP_calls"] == 1
          and report["adjoint_calls"] == 0, dict(ordinary_trajectory_steps=90, timestep_JVPs=30,
                                                 canonical_separate_tangent_primal_steps=30,
                                                 observation_JVPs=30, geometry_JVPs=1, VJPs=0))
    check("original sources unchanged through experiment", all(ref(name)["sha256"] == digest
                                                               for name, digest in original_sources.items()), True)
    report.update(status="measured", stage="complete", diagnostic_interpretation_admitted=True,
                  maximum_CFL={label: value.tolist() for label, value in maximum_cfl.items()},
                  terminal_FD=dict(scalar_FD=scalar_fd, scalar_JVP=scalar_jvp,
                                   scalar_pass=scalar_pass, groups_pass=groups.tolist()),
                  scope=spec["scope"])
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(),
                  diagnostic_interpretation_admitted=False)
finally:
    save()
print(json.dumps(dict(status=report["status"], stage=report["stage"], seconds=report["seconds"])), flush=True)
