"""Test a conditioning-predicted local radius of the fixed grid response."""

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
from veros.tools import get_periodic_interval

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "fixed-grid-candidate-radius-v1-specification.json"
spec = json.loads(SPEC.read_text())
directory = ROOT / "fixed-grid-candidate-radius-v1-gpu"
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
    check("original scales and boundary allowance", original_spec["FD_scales"] == [.01, .003, .001]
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
                  prior_main_ordinary_steps=630, prior_main_ordinary_responses=21, independent_cost_lineage=spec["independent_cost_lineage"])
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

    prior = json.loads(checked(spec["study"]).read_text())
    proof = json.loads(checked(spec["study_verification"]).read_text())
    conditioning = json.loads(checked(spec["conditioning"]).read_text())
    check("saved runtime compatibility", all(provenance[key] == prior["provenance"][key] for key in ("versions", "runtime", "native_extensions", "python", "devices")))
    check("verified saved candidate products", proof["status"] == "passed" and not proof["candidate_derivative_admission_passes"])
    check("conditioning predicts declared scales", spec["FD_scales"] == [3e-7, 1e-7]
          and min(abs(lane["taper_width_control_scale"]) for row in conditioning["coefficient_products"]
                  for lane in row["lanes"] if lane["taper_width_control_scale"] is not None) > 10 * max(spec["FD_scales"]))
    with np.load(checked(prior["candidate_geometry"])) as data:
        geometry = {name: jnp.asarray(data[name]) for name in ("dzt", "hfacT")}
    with np.load(checked(prior["candidate_geometry_tangent"])) as data:
        geometry_tangent = {name: jnp.asarray(data[name]) for name in ("dzt", "hfacT")}
    profile_fields = jax.jit(lambda t, s, w, f: jnp.stack([
        fixed_grid.depth_profiles(x[2:-2, 2:-2], (w*f)[2:-2, 2:-2], areas, edges)["profiles"]
        for x in (t, s)]))
    def native_profiles(day):
        if day == 30:
            return np.asarray(candidate["profiles"]), np.asarray(prior["candidate_native"]["profile_JVP"])
        with np.load(checked(prior["daily"][day]["arrays"])) as data:
            values = tuple(jnp.asarray(data[name]) for name in ("temp", "salt")) + (geometry["dzt"], geometry["hfacT"])
            tangents = tuple(jnp.asarray(data[name]) for name in ("temp_tangent", "salt_tangent")) + (geometry_tangent["dzt"], geometry_tangent["hfacT"])
        primal, tangent = jax.jvp(profile_fields, values, tangents)
        report["terminal_JVP_products"] += 1
        return host(primal), host(tangent)

    def difference(plus, minus, primal, tangent, epsilon):
        fd = (plus - minus) / (2*epsilon)
        errors = np.linalg.norm((fd-tangent) / host(scale), axis=2)
        norms = np.linalg.norm(tangent / host(scale), axis=2)
        scalar = (np.mean(((plus-host(target))/host(scale))**2) - np.mean(((minus-host(target))/host(scale))**2)) / (2*epsilon)
        scalar_jvp = float(np.mean(2*(primal-host(target))*tangent / host(scale)**2))
        groups = errors <= 1e-8 + 2e-3*norms
        scalar_pass = bool(np.isclose(scalar, scalar_jvp, rtol=2e-3, atol=1e-8))
        return dict(epsilon=epsilon, scalar_FD=float(scalar), scalar_JVP=scalar_jvp,
                    group_errors=errors.tolist(), group_norms=norms.tolist(), groups_pass=groups.tolist(),
                    scalar_pass=scalar_pass, all_pass=bool(groups.all() and scalar_pass))

    carries, frames, records = {}, {}, {}
    for i, epsilon in enumerate(spec["FD_scales"]):
        for label, sign in (("plus", 1), ("minus", -1)):
            key = f"epsilon-{i+1}-{label}"
            coordinate = spec["coordinate"] + sign*epsilon
            carries[key] = move(jnp.asarray(coordinate))
            geometry_checks(key, carries[key], coordinate)
            records[key] = dict(coordinate=coordinate, epsilon=epsilon, sign=sign, daily=[],
                geometry=archive(key+"-geometry", {name: getattr(carries[key].variables, name) for name in spec["geometry_fields"]}),
                initial=archive(key+"-initial", {name: getattr(carries[key].variables, name) for name in ("temp", "salt", "tau")}))
    report["trajectories"] = records
    report["stage"] = "first_day_preflight"
    for day in range(1, 31):
        primal, tangent = native_profiles(day)
        observations = {}
        for key, carry in carries.items():
            vs = carry.variables
            expected = expected_sources(carry)
            inputs = dict(input_Nsqr=vs.Nsqr[..., vs.tau], input_temp=vs.temp[..., vs.tau], input_salt=vs.salt[..., vs.tau],
                          input_ice=expected[1], pre_step_time=vs.time, pre_step_tau=vs.tau)
            carry, _ = prepared.step(carry)
            carries[key] = carry
            report["ordinary_response_steps"] += 1
            assert report["ordinary_response_steps"] <= 120
            verify_sources(carry, expected)
            values = monitor(carry)
            vs = carry.variables
            inputs.update(temp=vs.temp[..., vs.tau], salt=vs.salt[..., vs.tau], Nsqr=vs.Nsqr[..., vs.tau],
                          actual_kappaH=vs.kappaH, actual_forc_temp_surface=vs.forc_temp_surface,
                          actual_forc_salt_surface=vs.forc_salt_surface, K33=vs.K_33)
            observations[key] = host(observe(carry))
            records[key]["daily"].append(dict(day=day, arrays=archive(key+f"-day-{day:02d}", inputs),
                profiles=observations[key].tolist(), CFL=values[0].tolist(), physical_volume=float(values[1]),
                inventory=values[2].tolist(), minimum_salinity=float(values[3])))
        samples = []
        for i, epsilon in enumerate(spec["FD_scales"]):
            samples.append(difference(observations[f"epsilon-{i+1}-plus"], observations[f"epsilon-{i+1}-minus"], primal, tangent, epsilon))
        report["daily"].append(dict(day=day, native_profiles=primal.tolist(), native_profile_JVP=tangent.tolist(), FD=samples))
        memory(f"day{day}")
        if day == 1:
            check("first day unchanged profile and scalar tolerances", all(row["all_pass"] for row in samples), samples)
            report["stage"] = "thirty_day_response"
        save()
    for key, carry in carries.items():
        records[key]["endpoint"] = archive(key+"-endpoint", {name: getattr(carry.variables, name) for name in spec["FD_endpoint_fields"]})
        records[key]["profiles"] = host(observe(carry)).tolist()
        records[key]["value"] = float(terminal(carry))
    report["ordinary_responses"] = 4
    report["FD"] = report["daily"][-1]["FD"]
    report["local_radius_gate_passes"] = all(row["all_pass"] for row in report["FD"])
    check("exact operation counts", report["ordinary_response_steps"] == 120 and report["terminal_JVP_products"] == 29)
    check("model sources unchanged after run", all(ref(name)["sha256"] == digest for name, digest in sources.items()))
    report["status"] = "measured"
    report["decision"] = "Pending independent saved verification. Original scale failures and stop-before-fit rule are preserved."
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
finally:
    save()
print(json.dumps(dict(status=report["status"], seconds=report["seconds"], output=str(output))), flush=True)
