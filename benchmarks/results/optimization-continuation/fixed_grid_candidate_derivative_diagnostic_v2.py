"""Audit a fixed successful grid candidate without fitting or changing the study."""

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
from benchmarks.ad_demos import fixed_grid
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from veros.checkpointing import BinomialSchedule, CheckpointedIntegrator
from veros.tools import get_periodic_interval

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "fixed-grid-candidate-derivative-diagnostic-v2-specification.json"
spec = json.loads(SPEC.read_text())
directory = ROOT / "fixed-grid-candidate-derivative-diagnostic-v2-gpu"
directory.mkdir(exist_ok=False)
output = directory / "result.json"
started = time.perf_counter()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


report = dict(status="running", stage="source_and_scope", producer=ref(__file__), specification=ref(SPEC), checks=[],
              ordinary_response_steps=0, ordinary_responses=0, canonical_tangent_primal_steps=0, timestep_JVP_products=0,
              geometry_JVP_products=0, terminal_JVP_products=0, checkpoint_sweeps=0, geometry_VJP_contractions=0,
              fine_model_steps=0, optimizer_calls=0, daily=[], FD=[], memory=[],
              original_study_admission_changed=False, physical_model_changed=False, fitting_performed=False,
              candidate_original_derivative_gate_passes=False, diagnostic_interpretation_admitted=False)


def artifact_bytes():
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def save():
    report.update(seconds=time.perf_counter() - started, artifact_bytes=artifact_bytes())
    assert report["artifact_bytes"] <= spec["budget"]["maximum_artifact_bytes"]
    write_result(output, report)


def check(name, condition, detail=None):
    report["checks"].append(dict(name=name, passed=bool(condition), detail=detail))
    save()
    assert condition, name


def host(value):
    return np.array(np.asarray(jax.device_put(value, device=jax.devices("gpu")[0], may_alias=False)), copy=True)


def archive(name, values):
    path = directory / (name + ".npz")
    assert not path.exists()
    values = {name: value for name, value in values.items() if value.dtype != jax.dtypes.float0}
    upper = sum(value.size * value.dtype.itemsize + 4096 for value in values.values())
    assert artifact_bytes() + upper <= spec["budget"]["maximum_artifact_bytes"]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as destination:
        for key, value in values.items():
            with destination.open(key + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, host(value), allow_pickle=False)
    assert artifact_bytes() <= spec["budget"]["maximum_artifact_bytes"]
    return ref(path)


def compare(label, carry, item):
    fields = []
    with np.load(checked(item)) as saved:
        check(label + " native field set", set(saved.files) == set(carry.variables.fields()), len(saved.files))
        for name in saved.files:
            fields.append(dict(field=name, bitwise=bool(np.array_equal(host(getattr(carry.variables, name)), saved[name]))))
    check(label + " all121 fields bitwise", len(fields) == 121 and all(row["bitwise"] for row in fields), fields)


def memory(label):
    jax.effects_barrier()
    statistics = jax.devices("gpu")[0].memory_stats()
    report["memory"].append(dict(label=label, statistics=statistics))
    save()
    assert statistics["peak_bytes_in_use"] <= spec["budget"]["maximum_active_GPU_bytes"]


save()
try:
    original = json.loads(checked(spec["original"]).read_text())
    endpoints = json.loads(checked(spec["endpoints"]).read_text())
    endpoint_proof = json.loads(checked(spec["endpoint_verification"]).read_text())
    candidate = next(row for row in endpoints["trajectories"] if row["coordinate"] == spec["coordinate"])
    check("fixed finite candidate independently verified", endpoints["status"] == "measured" and endpoint_proof["status"] == "passed"
          and candidate["original_five_percent_target_passes"], candidate["value"])
    original_spec = json.loads(checked(original["specification"]).read_text())
    check("original scales and boundary allowance", spec["FD_scales"] == original_spec["FD_scales"] == [.01, .003, .001]
          and spec["coordinate"] == -.25 and original_spec["bounds"] == [-.25, .25], original_spec["numerical_criteria"]["boundary_derivatives"])
    sources = original["provenance"]["source_sha256"]
    check("original139 sources unchanged", len(sources) == 139 and all(ref(name)["sha256"] == digest for name, digest in sources.items()))
    reference = json.loads(checked(original_spec["reference"]).read_text())
    one_day = json.loads(checked(reference["parent"]).read_text())
    native = json.loads(checked(one_day["parent"]).read_text())
    config = dict(original["config"], artifact_directory=str(directory))
    provenance = collect(config, source_directory=directory / "sources")
    check("original lineage and separate extensions", all(provenance["source_sha256"][name] == digest for name, digest in sources.items())
          and {name: digest for name, digest in provenance["source_sha256"].items() if name not in sources} == spec["manifest_extensions"])
    report.update(config=config, provenance=provenance, original=spec["original"], endpoints=spec["endpoints"],
                  preserved_original_FD_failures=original["derivative_audits"][0]["FD"], preserved_finite_candidate=candidate,
                  prior_main_ordinary_steps=450, prior_main_ordinary_responses=15, independent_cost_lineage=spec["independent_cost_lineage"])
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    with np.load(checked(native["reference_state"])) as saved:
        check("native initial fields", set(saved.files) == set(ocean.initial.variables.fields()), len(saved.files))
        base = ocean.prepared.replace_variables(ocean.initial, **{name: jnp.asarray(saved[name]) for name in saved.files})
    fixed_grid.fixed_salinity_conductance(ocean.sim, float(base.variables.dzt[-1]))
    settings = ocean.sim.state.settings
    check("exact original numerical settings", dict(settings.items()) == original["settings"], dict(settings.items()))
    check("unchanged zero forcing controls", all(np.count_nonzero(host(getattr(base.variables, name))) == 0 for name in spec["zero_control_fields"]))
    prepared = ocean.sim.prepare_integrator(record_diagnostics=(), checkpoint=True)
    areas = fixed_grid.regional_areas(base.variables, settings, original_spec["regions_degrees"])
    edges = jnp.asarray(original_spec["depth_edges_m"])
    target = jnp.asarray(next(row for row in reference["samples"] if row["day"] == 30)["profiles"])
    scale = jnp.asarray([.05, .02])[:, None, None]
    observe = jax.jit(lambda state: fixed_grid.observe(state, areas, edges))
    terminal = lambda state: jnp.mean(((observe(state) - target) / scale)**2)
    move = jax.jit(lambda coordinate: prepared.with_vertical_grid(base, widths=fixed_grid.vertical_widths(base.variables.dzt, coordinate)))
    tangent_step = jax.jit(lambda state, tangent: jax.jvp(lambda carry: prepared.step(carry)[0], (state,), (tangent,)))

    @jax.jit
    def monitors(carry):
        vs = carry.variables
        u = jnp.max(abs(vs.u[2:-2, 2:-2, :, vs.tau]) * vs.maskU[2:-2, 2:-2] / (vs.cost[None, 2:-2, None] * vs.dxt[2:-2, None, None]))
        v = jnp.max(abs(vs.v[2:-2, 2:-2, :, vs.tau]) * vs.maskV[2:-2, 2:-2] / vs.dyt[None, 2:-2, None])
        width = vs.dzt * jnp.where(vs.maskT[2:-2, 2:-2], vs.hfacT[2:-2, 2:-2], 1)
        w = jnp.max(abs(vs.w[2:-2, 2:-2, :, vs.tau]) * vs.maskW[2:-2, 2:-2] / width)
        volume = vs.area_t[2:-2, 2:-2, None] * vs.dzt * vs.hfacT[2:-2, 2:-2]
        inventory = jnp.stack([jnp.sum(volume * getattr(vs, name)[2:-2, 2:-2, :, vs.tau]) for name in ("temp", "salt")])
        salt_min = jnp.min(jnp.where(vs.maskT, vs.salt[..., vs.tau], jnp.inf))
        return jnp.stack((jnp.maximum(u, v), w)) * settings.dt_tracer, jnp.sum(volume), inventory, salt_min

    def monitor(carry):
        prepared.check_status(carry)
        values = [host(value) for value in monitors(carry)]
        assert all(np.isfinite(value).all() for value in values) and values[0].max() <= .5 and values[-1] > 0
        return values

    @jax.jit
    def expected_sources(carry):
        vs = carry.variables
        (m1, f1), (m2, f2) = get_periodic_interval(vs.time, 360 * 86400., 30 * 86400., 12)
        monthly = {name: f1 * getattr(vs, name)[..., m1] + f2 * getattr(vs, name)[..., m2] for name in ("qnet", "qnec", "sst_clim", "sss_clim")}
        mask = vs.maskT[..., -1]
        heat = (monthly["qnet"] + monthly["qnec"] * (monthly["sst_clim"] - vs.temp[..., -1, vs.tau])) * mask / 3991.86795711963 / settings.rho_0
        ice = (vs.temp[..., -1, vs.tau] * mask < -1.8) & (heat < 0)
        salt = 1 / (30 * 86400.) * (monthly["sss_clim"] - vs.salt[..., -1, vs.tau]) * mask * vs.dzt[-1]
        salt = jnp.where(ice, 0, salt) * base.variables.dzt[-1] / vs.dzt[-1]
        return vs.Nsqr[..., vs.tau] < 0, ice, jnp.where(ice, 0, heat), salt

    def verify_sources(carry, expected):
        convective, ice, heat, salt = expected
        assert np.array_equal(host(carry.variables.kappaH), np.where(host(convective), 1., settings.kappaH_0))
        for name, value in (("forc_temp_surface", heat), ("forc_salt_surface", salt)):
            assert np.max(abs(host(getattr(carry.variables, name)) - host(value))) <= 1e-12

    native_volume = host(base.variables.area_t)[2:-2, 2:-2, None] * host(base.variables.dzt) * host(base.variables.hfacT)[2:-2, 2:-2]
    native_inventory = np.asarray([np.sum(native_volume.astype(np.longdouble) * host(getattr(base.variables, name))[2:-2, 2:-2, :, int(base.variables.tau)]) for name in ("temp", "salt")])

    def geometry_checks(label, carry, coordinate):
        vs = carry.variables
        widths = host(vs.dzt)
        check(label + " positive fixed physical grid", np.all(widths > 0) and np.all(host(vs.dzw) > 0)
              and abs(widths.sum() - host(base.variables.dzt).sum()) <= 1e-10
              and all(np.max(abs(host(getattr(vs, name)) - host(getattr(base.variables, name)))) <= 1e-9 for name in ("ht", "hu", "hv")))
        check(label + " unchanged topology", all(np.array_equal(host(getattr(vs, name)), host(getattr(base.variables, name))) for name in ("kbot", "maskT", "maskU", "maskV", "maskW")))
        check(label + " occupied fractions", all(np.isfinite(host(getattr(vs, name))).all() and np.all((host(getattr(vs, name)) >= 0) & (host(getattr(vs, name)) <= 1)) for name in ("hfacT", "hfacU", "hfacV")))
        cfl, volume, inventory, minimum_salt = monitor(carry)
        check(label + " conservative initial remap", np.isclose(volume, native_volume.sum(), rtol=1e-12, atol=1)
              and np.allclose(inventory, native_inventory, rtol=1e-12, atol=1))
        assert -.26 <= coordinate <= .25 and abs(coordinate - spec["coordinate"]) <= .0100000001

    report["stage"] = "candidate_native_tangent"
    point = jnp.asarray(spec["coordinate"], dtype=jnp.float64)
    carry, direction = jax.jvp(move, (point,), (jnp.asarray(1.),))
    initial = carry
    report["geometry_JVP_products"] = 1
    geometry_checks("candidate", carry, float(point))
    geometry = {name: getattr(carry.variables, name) for name in spec["geometry_fields"]}
    geometry.update(regions=areas, depth_edges=edges)
    report["candidate_geometry"] = archive("candidate-geometry", geometry)
    report["candidate_geometry_tangent"] = archive("candidate-geometry-tangent", {name: getattr(direction.variables, name) for name in spec["geometry_fields"]})
    for day in range(30):
        vs, tangent = carry.variables, direction.variables
        incoming = dict(temp=vs.temp[..., vs.tau], salt=vs.salt[..., vs.tau], temp_tangent=tangent.temp[..., vs.tau],
                        salt_tangent=tangent.salt[..., vs.tau], Nsqr=vs.Nsqr[..., vs.tau], Nsqr_tangent=tangent.Nsqr[..., vs.tau],
                        pre_step_tau=vs.tau, pre_step_time=vs.time)
        expected = expected_sources(carry)
        _, direction = tangent_step(carry, direction)
        report["timestep_JVP_products"] += 1
        carry, _ = prepared.step(carry)
        report["canonical_tangent_primal_steps"] += 1
        assert report["timestep_JVP_products"] <= 30 and report["canonical_tangent_primal_steps"] <= 30
        numbers = monitor(carry)
        verify_sources(carry, expected)
        incoming.update(K33=carry.variables.K_33, K33_tangent=direction.variables.K_33,
                        actual_kappaH=carry.variables.kappaH, input_ice=expected[1],
                        actual_forc_temp_surface=carry.variables.forc_temp_surface,
                        actual_forc_salt_surface=carry.variables.forc_salt_surface)
        daily = archive(f"candidate-day-{day + 1:02d}", incoming)
        report["daily"].append(dict(day=day + 1, arrays=daily, CFL=numbers[0].tolist(), physical_volume=float(numbers[1]), inventory=numbers[2].tolist(), minimum_salinity=float(numbers[3])))
        if day in (0, 14, 29):
            memory(f"native day{day + 1}")
        save()
    compare("canonical candidate versus saved ordinary", carry, candidate["state"])
    ordinary_profiles = host(observe(carry))
    check("candidate ordinary profiles and scalar bitwise", np.array_equal(ordinary_profiles, candidate["profiles"]) and float(terminal(carry)) == candidate["value"])
    tangent_value, scalar_jvp = jax.jvp(terminal, (carry,), (direction,))
    profile_value, profile_jvp = jax.jvp(observe, (carry,), (direction,))
    report["terminal_JVP_products"] = 2
    check("native observer primal", np.allclose(host(profile_value), candidate["profiles"], rtol=1e-10, atol=1e-9)
          and np.isclose(float(tangent_value), candidate["value"], rtol=1e-10, atol=1e-9))
    check("finite native JVP", np.isfinite(float(scalar_jvp)) and np.isfinite(host(profile_jvp)).all())
    report["candidate_native"] = dict(coordinate=float(point), value=float(tangent_value), scalar_JVP=float(scalar_jvp), profile_JVP=host(profile_jvp).tolist(),
                                      canonical_endpoint=archive("candidate-canonical-endpoint", dict(carry.variables.items())))
    report["stage"] = "candidate_checkpoint_reverse"
    save()
    driver = CheckpointedIntegrator(prepared, terminal_objective=terminal, reverse_compiler_options={"xla_backend_optimization_level": 0})
    result = driver.value_and_grad(initial, n_steps=30, schedule=BinomialSchedule(30, ram_checkpoints=16),
                                   checkpoint_device=jax.devices("gpu")[0], observer=lambda index, state: monitor(state))
    report["checkpoint_sweeps"] = 1
    _, pullback = jax.vjp(move, point)
    scalar_vjp = float(pullback(result.gradient)[0])
    report["geometry_VJP_contractions"] = 1
    report["candidate_native"].update(scalar_VJP=scalar_vjp, checkpoint_value=float(result.value), checkpoint_statistics=result.statistics,
                                      checkpoint_endpoint=archive("candidate-checkpoint-endpoint", dict(result.final.variables.items())),
                                      native_carry_gradient=archive("candidate-carry-gradient", dict(result.gradient.variables.items())))
    compare("checkpoint versus saved ordinary", result.final, candidate["state"])
    check("all floating carry gradients finite", all(np.isfinite(host(value)).all() for value in result.gradient.variables.values() if value.dtype != jax.dtypes.float0))
    check("candidate native transpose", np.isclose(float(scalar_jvp), scalar_vjp, rtol=1e-5, atol=1e-9), dict(JVP=float(scalar_jvp), VJP=scalar_vjp))
    check("candidate checkpoint primal", np.isclose(float(result.value), candidate["value"], rtol=1e-10, atol=1e-9))
    check("original schedule action counts", result.statistics["forward_steps"] == 30 and result.statistics["recomputed_steps"] == 46 and result.statistics["reverse_steps"] == 30, result.statistics)
    memory("checkpoint complete")
    report["stage"] = "candidate_original_scale_differences"
    consecutive = 0
    for index, epsilon in enumerate(spec["FD_scales"]):
        responses = {}
        for label, sign in (("plus", 1), ("minus", -1)):
            coordinate = float(point) + sign * epsilon
            path = move(jnp.asarray(coordinate, dtype=jnp.float64))
            geometry_checks(f"epsilon{epsilon}-{label}", path, coordinate)
            record = []
            for day in range(30):
                expected = expected_sources(path)
                path, _ = prepared.step(path)
                verify_sources(path, expected)
                report["ordinary_response_steps"] += 1
                assert report["ordinary_response_steps"] <= 180
                values = monitor(path)
                record.append(dict(day=day + 1, CFL=values[0].tolist(), physical_volume=float(values[1]), inventory=values[2].tolist(), minimum_salinity=float(values[3])))
            profiles, value = host(observe(path)), float(terminal(path))
            assert np.isfinite(profiles).all() and np.isfinite(value)
            required = {name: getattr(path.variables, name) for name in spec["FD_endpoint_fields"]}
            required.update(regions=areas, depth_edges=edges)
            responses[label] = dict(coordinate=coordinate, profiles=profiles.tolist(), value=value,
                                    endpoint=archive(f"epsilon-{index + 1}-{label}", required), monitor=record,
                                    feasible_optimization_candidate=original_spec["bounds"][0] <= coordinate <= original_spec["bounds"][1])
            report["ordinary_responses"] += 1
            assert report["ordinary_responses"] <= 6
            save()
            memory(f"FD epsilon{epsilon} {label} complete")
        plus, minus = responses["plus"], responses["minus"]
        fd = (plus["value"] - minus["value"]) / (2 * epsilon)
        difference = (np.asarray(plus["profiles"]) - np.asarray(minus["profiles"])) / (2 * epsilon)
        errors = np.linalg.norm((difference - host(profile_jvp)) / host(scale), axis=2)
        norms = np.linalg.norm(host(profile_jvp) / host(scale), axis=2)
        groups = errors <= 1e-8 + 2e-3 * norms
        scalar_pass = bool(np.isclose(fd, float(scalar_jvp), rtol=2e-3, atol=1e-8))
        all_pass = bool(groups.all() and scalar_pass)
        consecutive = consecutive + 1 if all_pass else 0
        report["FD"].append(dict(epsilon=epsilon, scalar_FD=fd, scalar_JVP=float(scalar_jvp), scalar_pass=scalar_pass,
                                  group_errors=errors.tolist(), group_norms=norms.tolist(), groups_pass=groups.tolist(), all_pass=all_pass, responses=responses))
        save()
    memory("all finite responses complete")
    check("exact diagnostic operation counts", report["ordinary_response_steps"] == 180 and report["ordinary_responses"] == 6
          and report["timestep_JVP_products"] == report["canonical_tangent_primal_steps"] == 30 and report["checkpoint_sweeps"] == 1
          and report["fine_model_steps"] == report["optimizer_calls"] == 0)
    check("original sources unchanged after diagnostic", all(ref(name)["sha256"] == digest for name, digest in sources.items()))
    report["candidate_original_derivative_gate_passes"] = consecutive >= 2
    # This is the original stop-before-fit gate at the fixed candidate.
    check("candidate original full-profile and objective differences", consecutive >= 2, report["FD"])
    report.update(status="measured", stage="complete", diagnostic_interpretation_admitted=True,
                  main_ordinary_steps_after_diagnostic=630, main_ordinary_responses_after_diagnostic=21, scope=spec["scope"])
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(),
                  decision="Preserve completed diagnostic measurements and the original scientific endpoint result. Stop before fitting or additional scales. Diagnostic failure does not establish an incorrect derivative or erase the finite target pass.")
finally:
    save()
print(json.dumps(dict(status=report["status"], stage=report["stage"], seconds=report["seconds"])), flush=True)
