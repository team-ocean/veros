"""Evaluate the two original bounded finite-grid endpoint trials."""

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
SPEC = ROOT / "fixed-grid-original-endpoint-trials-specification.json"
spec = json.loads(SPEC.read_text())
directory = ROOT / "fixed-grid-original-endpoint-trials-gpu"
directory.mkdir(exist_ok=False)
output = directory / "result.json"
started = time.perf_counter()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


report = dict(status="running", stage="source_compatibility", producer=ref(__file__), specification=ref(SPEC),
              checks=[], trajectories=[], ordinary_steps=0, ordinary_responses=0, new_AD_calls=0,
              fine_model_steps=0, optimizer_calls=0, native_model_override=False, original_failures_preserved=True,
              new_derivative_admission_performed=False, useful_finite_changes_evaluated=False, optimized=False)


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


def arrays(name, values):
    path = directory / (name + ".npz")
    assert not path.exists()
    upper = sum(value.size * value.dtype.itemsize + 4096 for value in values.values())
    assert artifact_bytes() + upper <= spec["budget"]["maximum_artifact_bytes"]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for key, value in values.items():
            with archive.open(key + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, host(value), allow_pickle=False)
    return ref(path)


save()
try:
    parent = json.loads(checked(spec["parent"]).read_text())
    hotspot = json.loads(checked(spec["hotspot"]).read_text())
    radius = json.loads(checked(spec["radius"]).read_text())
    useful = json.loads(checked(spec["useful_changes"]).read_text())
    radius_verification = json.loads(checked(spec["radius_verification"]).read_text())
    check("independent narrow gate and saved useful trials", radius_verification["status"] == "passed"
          and radius_verification["narrow_original_admission_passes"] and useful["status"] == "measured", True)
    verification = json.loads(checked(spec["verification"]).read_text())
    observer = json.loads(checked(spec["observer"]).read_text())
    check("primary evidence verification", verification["status"] == "passed" and observer["status"] == "measured", True)
    check("original failure and new mechanism evidence", parent["status"] == "failed" and hotspot["status"] == "measured", True)
    original_sources = parent["provenance"]["source_sha256"]
    check("all139 original source hashes unchanged", len(original_sources) == 139
          and all(ref(name)["sha256"] == digest for name, digest in original_sources.items()), len(original_sources))
    parent_spec = json.loads(checked(parent["specification"]).read_text())
    check("original bounds and exact two trials", parent_spec["bounds"] == [-.25, .25]
          and spec["responses"] == [["lower-bound", -.25], ["upper-bound", .25]], spec["responses"])
    check("main campaign accounting", parent["ordinary_coarse_steps"] + radius["ordinary_steps"] == 390
          and parent["ordinary_response_calls"] + radius["ordinary_responses"] == 13, True)
    for diagnostic in spec["independent_diagnostic_costs"]:
        checked(diagnostic["report"])
        checked(diagnostic["guard"])
    reference = json.loads(checked(parent_spec["reference"]).read_text())
    check("frozen reference verified", reference["status"] == "passed"
          and json.loads(checked(parent_spec["reference_verification"]).read_text())["status"] == "passed", True)
    one_day = json.loads(checked(reference["parent"]).read_text())
    native = json.loads(checked(one_day["parent"]).read_text())
    config = dict(parent["config"], artifact_directory=str(directory))
    provenance = collect(config, source_directory=directory / "sources")
    current_sources = provenance["source_sha256"]
    extensions = {name: digest for name, digest in current_sources.items() if name not in original_sources}
    check("source manifest extensions explicit", extensions == spec["manifest_extensions"]
          and all(current_sources[name] == digest for name, digest in original_sources.items()), extensions)
    report.update(config=config, provenance=provenance, parent=spec["parent"], preserved_larger_scales=parent["derivative_audits"][0]["FD"])
    ocean = ResearchOcean(config, CASES["geometry_trajectory"])
    with np.load(checked(native["reference_state"])) as archive:
        check("native initial field set identical", set(archive.files) == set(ocean.initial.variables.fields()), len(archive.files))
        base = ocean.prepared.replace_variables(ocean.initial, **{name: jnp.asarray(archive[name]) for name in archive.files})
    reference_surface_width = float(base.variables.dzt[-1])
    fixed_grid.fixed_salinity_conductance(ocean.sim, reference_surface_width)
    settings = ocean.sim.state.settings
    check("original settings identical", dict(settings.items()) == parent["settings"], dict(settings.items()))
    check("exact zero original forcing controls", all(np.count_nonzero(host(getattr(base.variables, name))) == 0
          for name in spec["zero_control_fields"]), spec["zero_control_fields"])
    prepared = ocean.sim.prepare_integrator(record_diagnostics=(), checkpoint=True)
    regions = fixed_grid.regional_areas(base.variables, settings, parent_spec["regions_degrees"])
    edges = jnp.asarray(parent_spec["depth_edges_m"])
    target = jnp.asarray(next(row for row in reference["samples"] if row["day"] == 30)["profiles"])
    scale = jnp.asarray([.05, .02])[:, None, None]
    observe = jax.jit(lambda carry: fixed_grid.observe(carry, regions, edges))
    terminal = lambda carry: jnp.mean(((observe(carry) - target) / scale)**2)
    move = jax.jit(lambda coordinate: prepared.with_vertical_grid(
        base, widths=fixed_grid.vertical_widths(base.variables.dzt, coordinate)))
    x, y = spec["hotspot_column"]

    @jax.jit
    def incoming(carry):
        vs = carry.variables
        (m1, f1), (m2, f2) = get_periodic_interval(vs.time, 360 * 86400., 30 * 86400., 12)
        monthly = {name: f1 * getattr(vs, name)[..., m1] + f2 * getattr(vs, name)[..., m2]
                   for name in ("qnet", "qnec", "sst_clim", "sss_clim")}
        t, s = vs.temp[..., -1, vs.tau], vs.salt[..., -1, vs.tau]
        mask = vs.maskT[..., -1]
        heat = (monthly["qnet"] + monthly["qnec"] * (monthly["sst_clim"] - t)) * mask / 3991.86795711963 / settings.rho_0
        salt = 1 / (30 * 86400.) * (monthly["sss_clim"] - s) * mask * vs.dzt[-1]
        ice = (t * mask < -1.8) & (heat < 0)
        salt = jnp.where(ice, 0, salt) * reference_surface_width / vs.dzt[-1]
        heat = jnp.where(ice, 0, heat)
        nsqr = vs.Nsqr[..., vs.tau]
        wet = vs.maskW[2:-2, 2:-2, :-1]
        margin = jnp.min(jnp.where(wet, abs(nsqr[2:-2, 2:-2, :-1]), jnp.inf))
        return nsqr < 0, ice, heat, salt, margin, nsqr[x, y]

    @jax.jit
    def monitor(carry):
        vs = carry.variables
        u = jnp.max(abs(vs.u[2:-2, 2:-2, :, vs.tau]) * vs.maskU[2:-2, 2:-2]
                    / (vs.cost[None, 2:-2, None] * vs.dxt[2:-2, None, None]))
        v = jnp.max(abs(vs.v[2:-2, 2:-2, :, vs.tau]) * vs.maskV[2:-2, 2:-2] / vs.dyt[None, 2:-2, None])
        width = vs.dzt * jnp.where(vs.maskT[2:-2, 2:-2], vs.hfacT[2:-2, 2:-2], 1)
        w = jnp.max(abs(vs.w[2:-2, 2:-2, :, vs.tau]) * vs.maskW[2:-2, 2:-2] / width)
        volume = vs.area_t[2:-2, 2:-2, None] * vs.dzt * vs.hfacT[2:-2, 2:-2]
        inventory = jnp.stack([jnp.sum(volume * getattr(vs, name)[2:-2, 2:-2, :, vs.tau]) for name in ("temp", "salt")])
        return jnp.stack((jnp.maximum(u, v), w)) * settings.dt_tracer, jnp.sum(volume), inventory

    base_depth = host(base.variables.ht)[2:-2, 2:-2]
    scientific_baseline = next(row for row in parent["evaluations"] if row["coordinate"] == 0.)
    audit = parent["derivative_audits"][0]
    original_ordinary = next(row for row in parent["evaluations"] if row.get("label") == "admission-ordinary")
    check("saved gradient compatibility", audit["coordinate"] == spec["coordinate"]
          and np.isclose(audit["JVP"], audit["VJP"], rtol=1e-5, atol=1e-9), dict(JVP=audit["JVP"], VJP=audit["VJP"]))
    report.update(reused_native_products=dict(profile_tangent=audit["profile_tangent"], scalar_JVP=audit["JVP"], scalar_VJP=audit["VJP"],
                                             native_tangent_state=audit["tangent_state"], ordinary_endpoint=original_ordinary["state"]),
                  reference_target=host(target).tolist(), comparison_scale=host(scale).tolist(), fixed_surface_conductance_width_m=reference_surface_width)
    baseline_row = next(row for row in radius["trajectories"] if row["label"] == "baseline")
    with np.load(checked(baseline_row["activity"])) as archive:
        baseline_schedule = {name: archive[name] for name in ("convective", "ice")}
    base_volume = host(base.variables.area_t)[2:-2, 2:-2, None] * host(base.variables.dzt) * host(base.variables.hfacT)[2:-2, 2:-2]
    initial_inventory_reference = np.array([np.sum(base_volume.astype(np.longdouble) * host(getattr(base.variables, name))[2:-2, 2:-2, :, int(base.variables.tau)]) for name in ("temp", "salt")])
    report.update(scientific_baseline_coordinate=0., scientific_baseline_value=scientific_baseline["value"],
                  linearization_coordinate=.05, linearization_value=original_ordinary["value"], cached_evidence=dict(original=spec["parent"], radius=spec["radius"], useful=spec["useful_changes"], verification=spec["radius_verification"]),
                  all_saved_candidate_scores=useful["trials"], prior_main_ordinary_steps=390, prior_main_ordinary_responses=13,
                  independent_diagnostic_costs=spec["independent_diagnostic_costs"])
    for label, coordinate in spec["responses"]:
        report["stage"] = label
        report["ordinary_responses"] += 1
        assert report["ordinary_responses"] <= 2
        carry = move(jnp.asarray(coordinate, dtype=jnp.float64))
        prepared.check_status(carry)
        vs = carry.variables
        geometry = {name: getattr(vs, name) for name in spec["geometry_fields"]}
        geometry.update(regions=regions, depth_edges=edges)
        geometry_ref = arrays(label + "-geometry", geometry)
        widths = host(vs.dzt)
        depth_errors = {name: float(np.max(abs(host(getattr(vs, name))[2:-2, 2:-2] - host(getattr(base.variables, name))[2:-2, 2:-2]))) for name in ("ht", "hu", "hv")}
        depth_error = max(depth_errors.values())
        check(label + " physical grid domain", np.all(widths > 0) and abs(float(widths.sum() - host(base.variables.dzt).sum())) <= 1e-10
              and depth_error <= 1e-9, dict(normalized_widths=(widths / widths.sum()).tolist(), total_depth_m=float(widths.sum()), maximum_depth_error_m=depth_error, depth_errors_m=depth_errors))
        topology = {name: bool(np.array_equal(host(getattr(vs, name)), host(getattr(base.variables, name)))) for name in ("kbot", "maskT", "maskU", "maskV", "maskW")}
        check(label + " topology remains original", all(topology.values()), topology)
        fraction_changes = {name: dict(maximum_absolute_change=float(np.max(abs(host(getattr(vs, name)) - host(getattr(base.variables, name))))),
                                      changed_cells=int(np.count_nonzero(host(getattr(vs, name)) != host(getattr(base.variables, name))))) for name in ("hfacT", "hfacU", "hfacV")}
        check(label + " fractions admissible", all(np.isfinite(host(getattr(vs, name))).all() and np.all((host(getattr(vs, name)) >= 0) & (host(getattr(vs, name)) <= 1)) for name in fraction_changes), fraction_changes)
        initial_cfl, initial_volume, initial_inventory = (host(value) for value in monitor(carry))
        check(label + " initial conservative volume and T/S remap", np.isclose(initial_volume, np.sum(base_volume), rtol=1e-12, atol=1)
              and np.allclose(initial_inventory, initial_inventory_reference, rtol=1e-12, atol=1),
              dict(volume_relative_error=float(initial_volume / np.sum(base_volume) - 1), inventory_relative_errors=np.asarray((initial_inventory - initial_inventory_reference) / np.maximum(abs(initial_inventory_reference), 1), dtype=float).tolist()))
        initial_tracers = arrays(label + "-initial-tracers", dict(temp=vs.temp[..., vs.tau], salt=vs.salt[..., vs.tau]))
        record = dict(convective=[], ice=[], input_Nsqr_column=[], input_min_abs_owned_Nsqr=[], K33_column=[], profiles=[], CFL=[], physical_volume=[], inventories=[],
                      pre_step_time=[], pre_step_tau=[], minimum_wet_salinity=[])
        coefficient_matches, flux_errors = [], []
        for step in range(30):
            vs = carry.variables
            assert int(vs.itt) == step and float(vs.time) == step * settings.dt_tracer
            conv, ice, expected_heat, expected_salt, margin, column_nsqr = incoming(carry)
            record["convective"].append(host(conv))
            record["ice"].append(host(ice))
            record["input_Nsqr_column"].append(host(column_nsqr))
            record["input_min_abs_owned_Nsqr"].append(host(margin))
            record["pre_step_time"].append(host(vs.time))
            record["pre_step_tau"].append(host(vs.tau))
            carry, _ = prepared.step(carry)
            report["ordinary_steps"] += 1
            assert report["ordinary_steps"] <= 60
            prepared.check_status(carry)
            actual_kappa = host(carry.variables.kappaH)
            coefficient_matches.append(bool(np.array_equal(actual_kappa, np.where(record["convective"][-1], 1., settings.kappaH_0))))
            assert coefficient_matches[-1], (label, step, "original convection rule")
            errors = [float(np.max(abs(host(getattr(carry.variables, field)) - host(expected))))
                      for field, expected in (("forc_temp_surface", expected_heat), ("forc_salt_surface", expected_salt))]
            assert max(errors) <= 1e-12, (label, step, errors)
            flux_errors.append(errors)
            cfl, volume, inventory = (host(value) for value in monitor(carry))
            wet_salt = host(carry.variables.salt[..., carry.variables.tau])[host(carry.variables.maskT).astype(bool)]
            assert np.isfinite(wet_salt).all() and np.all(wet_salt > 0), (label, step, "positive finite wet salinity")
            record["minimum_wet_salinity"].append(np.min(wet_salt))
            profiles = host(observe(carry))
            k33 = host(carry.variables.K_33[x, y])
            assert all(np.isfinite(value).all() for value in (cfl, volume, inventory, profiles, k33))
            assert cfl.max() <= parent_spec["maximum_CFL"]
            for key, value in (("CFL", cfl), ("physical_volume", volume), ("inventories", inventory), ("profiles", profiles), ("K33_column", k33)):
                record[key].append(value)
            if step in (0, 14, 29):
                save()
        payload = {key: np.stack(value) for key, value in record.items()}
        payload.update(initial_volume=initial_volume, initial_inventories=initial_inventory,
                       initial_CFL=initial_cfl, wet_internal=host(carry.variables.maskW[2:-2, 2:-2, :-1]))
        recorded = arrays(label + "-activity", payload)
        finite_fields = {name: bool(np.isfinite(host(value)).all()) for name, value in carry.variables.items() if np.issubdtype(value.dtype, np.floating)}
        check(label + " all floating endpoint fields finite", all(finite_fields.values()), finite_fields)
        state = arrays(label + "-endpoint", dict(carry.variables.items()))
        profiles = host(observe(carry))
        value = float(terminal(carry))
        assert np.isfinite(value)
        activity = None
        if baseline_schedule is not None:
            changed = (payload["convective"] != baseline_schedule["convective"])[:, 2:-2, 2:-2, :-1] & payload["wet_internal"][None]
            ice_changed = (payload["ice"] != baseline_schedule["ice"])[:, 2:-2, 2:-2]
            activity = dict(convection_changed_interface_steps=int(changed.sum()), convection_per_step=changed.sum(axis=(1, 2, 3)).tolist(),
                            ice_changed_cell_steps=int(ice_changed.sum()), ice_per_step=ice_changed.sum(axis=(1, 2)).tolist())
        row = dict(label=label, coordinate=coordinate, profiles=profiles.tolist(), value=value, geometry=geometry_ref, activity=recorded, state=state,
                   changed_activity=activity, original_convection_coefficients_identical=all(coefficient_matches),
                   surface_flux_parity_max_absolute_error=np.max(flux_errors, axis=0).tolist(), maximum_CFL=payload["CFL"].max(axis=0).tolist(),
                   initial_physical_volume_m3=float(initial_volume), maximum_volume_relative_drift=float(np.max(abs(payload["physical_volume"] / initial_volume - 1))),
                   initial_inventory_K_m3_gkg_m3=initial_inventory.tolist(), terminal_inventory_K_m3_gkg_m3=payload["inventories"][-1].tolist())
        if report["trajectories"]:
            row["initial_volume_relative_to_previous_endpoint"] = float(initial_volume / report["trajectories"][0]["initial_physical_volume_m3"] - 1)
        row.update(initial_tracers=initial_tracers, hfac_changes=fraction_changes, topology=topology,
                   initial_inventory_reference=np.asarray(initial_inventory_reference, dtype=float).tolist(),
                   score_change_from_linearization=value - original_ordinary["value"],
                   native_predicted_score_change=audit["JVP"] * (coordinate - .05),
                   relative_improvement_from_original_zero=1 - value / scientific_baseline["value"],
                   original_five_percent_target_passes=1 - value / scientific_baseline["value"] >= .05)
        report["trajectories"].append(row)
        save()
        memory = jax.devices("gpu")[0].memory_stats()
        report.setdefault("memory", []).append(dict(label=label, statistics=memory))
        assert memory["peak_bytes_in_use"] <= spec["budget"]["maximum_active_GPU_bytes"]
    check("exact bounded counts", report["ordinary_steps"] == 60 and report["ordinary_responses"] == 2
          and report["new_AD_calls"] == report["fine_model_steps"] == report["optimizer_calls"] == 0, True)
    check("sources remain unchanged", all(ref(name)["sha256"] == digest for name, digest in original_sources.items()), True)
    report.update(status="measured", stage="complete", scope=spec["scope"], useful_finite_changes_evaluated=True, optimizer_automatically_admitted=False,
                  main_campaign_ordinary_steps_cumulative=450, main_campaign_ordinary_responses_cumulative=15,
                  best_new_endpoint=min(report["trajectories"], key=lambda row: row["value"]))
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
finally:
    save()
print(json.dumps(dict(status=report["status"], stage=report["stage"], seconds=report["seconds"])), flush=True)
