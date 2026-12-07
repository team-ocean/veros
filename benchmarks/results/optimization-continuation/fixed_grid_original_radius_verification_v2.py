"""Independently verify archived original-model narrow-radius differences."""

import ast
import hashlib
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "fixed-grid-original-radius-verification-v2-specification.json"
OUTPUT = ROOT / "fixed-grid-original-radius-verification-v2.json"
RESULT = dict(status="running", checks=[])


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


def check(name, condition, detail=None):
    RESULT["checks"].append(dict(name=name, passed=bool(condition), detail=detail))
    assert condition, name


def read(item, names=None):
    with np.load(checked(item)) as archive:
        return {name: archive[name] for name in (archive.files if names is None else names)}


def run():
    assert not OUTPUT.exists()
    started = time.perf_counter()
    spec = json.loads(SPEC.read_text())
    radius = json.loads(checked(spec["radius"]).read_text())
    guard = json.loads(checked(spec["radius_guard"]).read_text())
    original = json.loads(checked(radius["parent"]).read_text())
    original_spec = json.loads(checked(original["specification"]).read_text())
    hotspot = json.loads(checked(spec["hotspot"]).read_text())
    RESULT.update(producer=ref(__file__), specification=ref(SPEC), parents=[spec["radius"], spec["radius_guard"], spec["hotspot"]])
    check("campaign terminal and guard clean", radius["status"] == "measured" and radius["stage"] == "complete" and "status" not in guard and "stop_reason" not in guard)
    check("all primary checks pass", all(row["passed"] for row in radius["checks"]))
    check("exact bounded operations", radius["ordinary_steps"] == 150 and radius["ordinary_responses"] == 5
          and radius["new_AD_calls"] == radius["fine_model_steps"] == radius["optimizer_calls"] == 0)
    campaign_spec = json.loads(checked(radius["specification"]).read_text())
    checked(radius["producer"])
    check("two frozen scales only", campaign_spec["FD_scales"] == [1e-6, 3e-7] and [row["epsilon"] for row in radius["FD"]] == [1e-6, 3e-7])
    original_sources = original["provenance"]["source_sha256"]
    with zipfile.ZipFile(radius["provenance"]["source_snapshot"]) as archive:
        for name, digest in radius["provenance"]["source_sha256"].items():
            check("source snapshot " + name, hashlib.sha256(archive.read(name)).hexdigest() == digest and ref(name)["sha256"] == digest)
    check("immutable139 source lineage", len(original_sources) == 139 and all(radius["provenance"]["source_sha256"][name] == digest for name, digest in original_sources.items()))
    settings_check = next(row for row in radius["checks"] if row["name"] == "original settings identical")
    check("recorded exact original settings", settings_check["passed"] and settings_check["detail"] == original["settings"])
    config = dict(radius["config"])
    config["artifact_directory"] = original["config"]["artifact_directory"]
    check("original config except artifact directory", config == original["config"])
    check("original failures preserved", original["status"] == "failed" and radius["preserved_larger_scales"] == original["derivative_audits"][0]["FD"]
          and all(not row["objective_passes"] and not any(any(group) for group in row["groups_pass"]) for row in radius["preserved_larger_scales"]))
    audit = original["derivative_audits"][0]
    check("native products reused verbatim", radius["reused_native_products"]["profile_tangent"] == audit["profile_tangent"]
          and radius["reused_native_products"]["scalar_JVP"] == audit["JVP"] and radius["reused_native_products"]["scalar_VJP"] == audit["VJP"])
    reference = json.loads(checked(original_spec["reference"]).read_text())
    target = np.asarray(next(row for row in reference["samples"] if row["day"] == 30)["profiles"])
    check("unchanged frozen target", np.array_equal(target, radius["reference_target"]))
    one_day = json.loads(checked(reference["parent"]).read_text())
    native = json.loads(checked(one_day["parent"]).read_text())
    initial = read(native["reference_state"])
    original_endpoint = next(row for row in original["evaluations"] if row.get("label") == "admission-ordinary")
    baseline = read(radius["trajectories"][0]["state"])
    old_baseline = read(original_endpoint["state"])
    check("all121 fresh baseline native fields bitwise", len(baseline) == len(old_baseline) == 121
          and set(baseline) == set(old_baseline) and all(np.array_equal(value, old_baseline[name]) for name, value in baseline.items()))
    check("fresh baseline profiles and scalar bitwise", radius["trajectories"][0]["profiles"] == original_endpoint["profiles"] and radius["trajectories"][0]["value"] == original_endpoint["value"])
    oracle_tree = ast.parse(checked(spec["observer_oracle"]).read_text())
    functions = [node for node in oracle_tree.body if isinstance(node, ast.FunctionDef) and node.name in ("regions", "profiles")]
    namespace = dict(np=np, parent=dict(settings=original["settings"]), spec=original_spec)
    exec(compile(ast.Module(body=functions, type_ignores=[]), spec["observer_oracle"]["path"], "exec"), namespace)
    area = namespace["regions"](initial)
    initial_volume = initial["area_t"][2:-2, 2:-2, None] * initial["dzt"] * initial["hfacT"][2:-2, 2:-2]
    initial_inventory = np.array([np.sum(initial_volume.astype(np.longdouble) * initial[name][2:-2, 2:-2, :, int(initial["tau"])]) for name in ("temp", "salt")])
    activity_parent = json.loads(checked(spec["prior_activity"]).read_text())
    prior_activity = read(next(row for row in activity_parent["trajectories"] if row["label"] == "baseline")["arrays"],
                          ("Nsqr", "active_convective_mask", "output_kappaH"))
    base_schedule, reconstructed, endpoint_rows = None, {}, []
    for row in radius["trajectories"]:
        state, geometry, record = read(row["state"]), read(row["geometry"]), read(row["activity"])
        for name in campaign_spec["geometry_fields"]:
            check(row["label"] + " endpoint geometry " + name, np.array_equal(state[name], geometry[name]))
        check(row["label"] + " fixed physical area", np.allclose(area, geometry["regions"], rtol=1e-12, atol=.01))
        check(row["label"] + " widths and physical depths", np.all(state["dzt"] > 0) and abs(np.sum(state["dzt"]) - np.sum(initial["dzt"])) <= 1e-10
              and all(np.max(abs(state[name] - initial[name])) <= 1e-9 for name in ("ht", "hu", "hv")))
        for name in ("maskT", "maskU", "maskV", "kbot"):
            check(row["label"] + " physical topology " + name, np.array_equal(state[name], initial[name]))
        profiles = namespace["profiles"](state, area)
        check(row["label"] + " independent physical profile", np.allclose(profiles, row["profiles"], rtol=1e-12, atol=1e-10), float(np.max(abs(profiles - row["profiles"]))))
        scalar = float(np.mean(((profiles - target) / np.array([.05, .02])[:, None, None])**2))
        check(row["label"] + " independent scalar", np.isclose(scalar, row["value"], rtol=1e-10, atol=1e-9), dict(independent=scalar, saved=row["value"]))
        reconstructed[row["label"]] = profiles
        check(row["label"] + " complete schedules", record["convective"].shape == (30, 94, 44, 15) and record["ice"].shape == (30, 94, 44)
              and record["convective"].dtype == record["ice"].dtype == bool and np.array_equal(record["pre_step_time"], np.arange(30) * 86400)
              and np.array_equal(record["pre_step_tau"], [1, 2, 0] * 10))
        check(row["label"] + " daily finite physical monitors", all(np.isfinite(record[name]).all() for name in ("K33_column", "profiles", "CFL", "physical_volume", "inventories"))
              and record["CFL"].max() <= .5 and np.all(record["physical_volume"] > 0))
        volume = state["area_t"][2:-2, 2:-2, None] * state["dzt"] * state["hfacT"][2:-2, 2:-2]
        inventory = np.array([np.sum(volume.astype(np.longdouble) * state[name][2:-2, 2:-2, :, int(state["tau"])]) for name in ("temp", "salt")])
        check(row["label"] + " physical volume and endpoint inventory", np.isclose(volume.sum(), record["physical_volume"][-1], rtol=1e-12, atol=1)
              and np.allclose(inventory, record["inventories"][-1], rtol=1e-12, atol=1))
        check(row["label"] + " conservative initial remap inventory", np.allclose(record["initial_inventories"], initial_inventory, rtol=1e-12, atol=1))
        check(row["label"] + " fixed volume through trajectory", np.allclose(record["physical_volume"], record["initial_volume"], rtol=1e-12, atol=1))
        old = int(state["taum1"])
        conv = state["Nsqr"][..., old] < 0
        check(row["label"] + " last complete convection predicate and actual coefficient", np.array_equal(conv, record["convective"][-1])
              and np.array_equal(state["kappaH"], np.where(conv, 1., original["settings"]["kappaH_0"])))
        pre_step_seconds = float(state["time"]) - 86400
        month = int(pre_step_seconds // (30 * 86400))
        f = (pre_step_seconds - month * 30 * 86400) / (30 * 86400)
        monthly = {name: (1 - f) * state[name][..., month] + f * state[name][..., (month + 1) % 12] for name in ("qnet", "qnec", "sst_clim", "sss_clim")}
        mask = state["maskT"][..., -1]
        heat = (monthly["qnet"] + monthly["qnec"] * (monthly["sst_clim"] - state["temp"][..., -1, old])) * mask / 3991.86795711963 / original["settings"]["rho_0"]
        ice = (state["temp"][..., -1, old] * mask < -1.8) & (heat < 0)
        salt = 1 / (30 * 86400.) * (monthly["sss_clim"] - state["salt"][..., -1, old]) * mask * state["dzt"][-1]
        salt = np.where(ice, 0, salt) * float(initial["dzt"][-1]) / state["dzt"][-1]
        heat = np.where(ice, 0, heat)
        check(row["label"] + " last complete ice and actual flux", np.array_equal(ice, record["ice"][-1])
              and np.allclose(heat, state["forc_temp_surface"], rtol=1e-10, atol=1e-12)
              and np.allclose(salt, state["forc_salt_surface"], rtol=1e-10, atol=1e-12))
        vs_tau = int(state["tau"])
        u = np.max(abs(state["u"][2:-2, 2:-2, :, vs_tau]) * state["maskU"][2:-2, 2:-2] / (state["cost"][None, 2:-2, None] * state["dxt"][2:-2, None, None]))
        v = np.max(abs(state["v"][2:-2, 2:-2, :, vs_tau]) * state["maskV"][2:-2, 2:-2] / state["dyt"][None, 2:-2, None])
        thickness = state["dzt"] * np.where(state["maskT"][2:-2, 2:-2], state["hfacT"][2:-2, 2:-2], 1)
        w = np.max(abs(state["w"][2:-2, 2:-2, :, vs_tau]) * state["maskW"][2:-2, 2:-2] / thickness)
        check(row["label"] + " independent endpoint CFL", np.allclose([max(u, v) * 86400, w * 86400], record["CFL"][-1], rtol=1e-12, atol=1e-12))
        check(row["label"] + " endpoint hotspot K33", np.array_equal(state["K_33"][80, 12], record["K33_column"][-1]))
        if base_schedule is None:
            base_schedule = record
            check("full baseline30day convection schedule matches original raw Nsqr", np.array_equal(record["convective"], prior_activity["Nsqr"] < 0)
                  and np.array_equal(prior_activity["output_kappaH"], np.where(record["convective"], 1., original["settings"]["kappaH_0"])))
        else:
            changed = (record["convective"] != base_schedule["convective"])[:, 2:-2, 2:-2, :-1] & record["wet_internal"][None]
            ice_changed = (record["ice"] != base_schedule["ice"])[:, 2:-2, 2:-2]
            check(row["label"] + " independently recomputed complete mask parity", int(changed.sum()) == row["changed_activity"]["convection_changed_interface_steps"] == 0
                  and int(ice_changed.sum()) == row["changed_activity"]["ice_changed_cell_steps"] == 0)
        endpoint_rows.append(dict(label=row["label"], independently_reconstructed_scalar=scalar, profile_max_absolute_error=float(np.max(abs(profiles - row["profiles"]))),
                                  inventory_change_K_m3_gkg_m3=np.asarray(inventory - initial_inventory, dtype=float).tolist()))
    scale = np.array([.05, .02])[:, None, None]
    tangent = np.array(audit["profile_tangent"])
    samples = []
    for index, previous in enumerate(radius["FD"], 1):
        plus = next(row for row in radius["trajectories"] if row["label"] == f"radius{index}-plus")
        minus = next(row for row in radius["trajectories"] if row["label"] == f"radius{index}-minus")
        eps = previous["epsilon"]
        fd = (np.array(plus["profiles"]) - np.array(minus["profiles"])) / (2 * eps)
        error = np.linalg.norm((fd - tangent) / scale, axis=2)
        norm = np.linalg.norm(tangent / scale, axis=2)
        groups = error <= 1e-8 + 2e-3 * norm
        scalar = (float(plus["value"]) - float(minus["value"])) / (2 * eps)
        scalar_pass = bool(np.isclose(scalar, audit["JVP"], rtol=2e-3, atol=1e-8))
        check(f"scale{eps} exact original gates from saved values", np.array_equal(error, previous["group_errors"]) and np.array_equal(groups, previous["groups_pass"])
              and scalar == previous["scalar_FD"] and scalar_pass == previous["scalar_pass"] and groups.all() and scalar_pass)
        independent_plus, independent_minus = reconstructed[plus["label"]], reconstructed[minus["label"]]
        independent_fd = (independent_plus - independent_minus) / (2 * eps)
        independent_error = np.linalg.norm((independent_fd - tangent) / scale, axis=2)
        independent_scalar = (np.mean(((independent_plus - target) / scale)**2) - np.mean(((independent_minus - target) / scale)**2)) / (2 * eps)
        check(f"scale{eps} independent physical quadrature gates", np.all(independent_error <= 1e-8 + 2e-3 * norm)
              and np.isclose(independent_scalar, audit["JVP"], rtol=2e-3, atol=1e-8))
        samples.append(dict(epsilon=eps, scalar_FD=scalar, scalar_JVP=audit["JVP"], group_errors=error.tolist(), independent_group_errors=independent_error.tolist(), independent_scalar_FD=float(independent_scalar)))
    check("complex hotspot evidence retained", hotspot["local_coefficient_product"]["passed"] and hotspot["explicit_flux_product_check"]["passed"]
          and hotspot["recovered_input_tangent"] and not hotspot["mechanism_causally_isolated"])
    RESULT.update(status="passed", baseline_native_fields_bitwise=121, samples=samples, endpoints=endpoint_rows, resource_budget=guard["resource_budget"],
                  original_larger_failures=radius["preserved_larger_scales"], new_ocean_steps=0, new_AD_calls=0, seconds=time.perf_counter() - started,
                  narrow_original_admission_passes=True, physical_or_global_radius_certified=False, convergence_order_established=False,
                  intermediate_evidence_scope="All30convective/ice masks are saved and directly compared for all5paths. Original baseline rawNsqr/actualkappa arrays independently support the baseline30step rule. All5laststep rawNsqr/kappa/ice/actualflux and endpointCFL/inventory are independently reconstructed. Intermediate response actualkappa/flux and dailyCFL/inventories are producer-asserted/recorded monitors; their rawfullfields were not saved. No claim of independent rawarray reconstruction for those intermediate quantities.",
                  inventory_scope="Initial conservative-remap and final physical inventories are independently reconstructed. Forced response inventory changes include external and interior discrete effects; no closed full heat/salt budget is asserted.",
                  scope=spec["scope"])


if __name__ == "__main__":
    assert not OUTPUT.exists(), "Preserve earlier evidence"
    try:
        run()
    except Exception as error:
        RESULT.update(status="failed", error=repr(error), traceback=traceback.format_exc())
    OUTPUT.write_text(json.dumps(RESULT, indent=2) + "\n")
    print(json.dumps(dict(status=RESULT["status"], output=str(OUTPUT), checks=len(RESULT["checks"]))))
