"""Independently reconstruct saved original-model grid endpoint trials."""

import ast
import hashlib
import json
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "fixed-grid-original-endpoint-verification-specification.json"
OUTPUT = ROOT / "fixed-grid-original-endpoint-verification.json"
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


def read(item):
    with np.load(checked(item)) as archive:
        return {name: archive[name] for name in archive.files}


def run():
    started = time.perf_counter()
    spec = json.loads(SPEC.read_text())
    study = json.loads(checked(spec["study"]).read_text())
    guard = json.loads(checked(spec["study_guard"]).read_text())
    frozen = json.loads(checked(spec["study_specification"]).read_text())
    checked(study["producer"])
    check("frozen study specification", study["specification"] == spec["study_specification"])
    check("terminal primary campaign and clean guard", study["status"] == "measured" and study["stage"] == "complete" and "status" not in guard and "stop_reason" not in guard)
    check("all primary checks pass", all(row["passed"] for row in study["checks"]))
    check("exact bounded operation counts", study["ordinary_steps"] == 60 and study["ordinary_responses"] == 2
          and study["new_AD_calls"] == study["fine_model_steps"] == study["optimizer_calls"] == 0
          and study["main_campaign_ordinary_steps_cumulative"] == 450 and study["main_campaign_ordinary_responses_cumulative"] == 15)
    original = json.loads(checked(frozen["parent"]).read_text())
    original_spec = json.loads(checked(original["specification"]).read_text())
    radius_verification = json.loads(checked(frozen["radius_verification"]).read_text())
    useful = json.loads(checked(frozen["useful_changes"]).read_text())
    check("prerequisites preserved", radius_verification["status"] == "passed" and radius_verification["narrow_original_admission_passes"] and useful["status"] == "measured")
    check("scientific definition unchanged", original_spec["bounds"] == [-.25, .25]
          and original_spec["scientific_criterion"]["relative_frozen_reference_score_reduction"] == .05
          and [(row["label"], row["coordinate"]) for row in study["trajectories"]] == [("lower-bound", -.25), ("upper-bound", .25)])
    sources = original["provenance"]["source_sha256"]
    with zipfile.ZipFile(study["provenance"]["source_snapshot"]) as archive:
        for name, digest in study["provenance"]["source_sha256"].items():
            check("immutable snapshot " + name, hashlib.sha256(archive.read(name)).hexdigest() == digest and ref(name)["sha256"] == digest)
    check("all139 original sources and separate extensions", len(sources) == 139
          and all(study["provenance"]["source_sha256"][name] == digest for name, digest in sources.items())
          and {name: digest for name, digest in study["provenance"]["source_sha256"].items() if name not in sources} == frozen["manifest_extensions"])
    config = dict(study["config"])
    config["artifact_directory"] = original["config"]["artifact_directory"]
    settings = next(row["detail"] for row in study["checks"] if row["name"] == "original settings identical")
    check("original config and settings", config == original["config"] and settings == original["settings"])
    for cost in frozen["independent_diagnostic_costs"]:
        checked(cost["report"])
        checked(cost["guard"])
    check("diagnostic costs retained separately", study["independent_diagnostic_costs"] == frozen["independent_diagnostic_costs"])
    check("previous failed scales retained", study["preserved_larger_scales"] == original["derivative_audits"][0]["FD"] and original["status"] == "failed")
    reference = json.loads(checked(original_spec["reference"]).read_text())
    one_day = json.loads(checked(reference["parent"]).read_text())
    native = json.loads(checked(one_day["parent"]).read_text())
    initial = read(native["reference_state"])
    target = np.asarray(next(row for row in reference["samples"] if row["day"] == 30)["profiles"])
    check("frozen target unchanged", np.array_equal(target, study["reference_target"]))
    baseline = next(row for row in original["evaluations"] if row["coordinate"] == 0.)
    linearization = next(row for row in original["evaluations"] if row.get("label") == "admission-ordinary")
    gradient = original["derivative_audits"][0]["JVP"]
    check("original coordinate-zero scientific baseline", study["scientific_baseline_coordinate"] == 0.
          and study["scientific_baseline_value"] == baseline["value"] and study["linearization_coordinate"] == .05
          and study["linearization_value"] == linearization["value"])
    tree = ast.parse(checked(spec["observer_oracle"]).read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ("regions", "profiles")]
    namespace = dict(np=np, spec=original_spec, parent=dict(settings=settings))
    exec(compile(ast.Module(body=functions, type_ignores=[]), spec["observer_oracle"]["path"], "exec"), namespace)
    areas = namespace["regions"](initial)
    native_volume = initial["area_t"][2:-2, 2:-2, None] * initial["dzt"] * initial["hfacT"][2:-2, 2:-2]
    native_inventory = np.array([np.sum(native_volume.astype(np.longdouble) * initial[name][2:-2, 2:-2, :, int(initial["tau"])]) for name in ("temp", "salt")])
    radius = json.loads(checked(frozen["radius"]).read_text())
    base_masks = read(next(row for row in radius["trajectories"] if row["label"] == "baseline")["activity"])
    rows = []
    for row in study["trajectories"]:
        label = row["label"]
        state, geometry, tracers, record = read(row["state"]), read(row["geometry"]), read(row["initial_tracers"]), read(row["activity"])
        check(label + " complete finite native endpoint", len(state) == 121 and all(np.isfinite(value).all() for value in state.values() if np.issubdtype(value.dtype, np.floating)))
        for name in frozen["geometry_fields"]:
            check(label + " fixed endpoint geometry " + name, np.array_equal(state[name], geometry[name]))
        for name in ("kbot", "maskT", "maskU", "maskV", "maskW"):
            check(label + " unchanged physical topology " + name, np.array_equal(state[name], initial[name]))
        check(label + " normalized positive widths and fixed physical depths", np.all(state["dzt"] > 0) and np.all(state["dzw"] > 0)
              and abs(np.sum(state["dzt"]) - np.sum(initial["dzt"])) <= 1e-10
              and all(np.max(abs(state[name] - initial[name])) <= 1e-9 for name in ("ht", "hu", "hv")))
        for name in ("hfacT", "hfacU", "hfacV"):
            fractions = state[name]
            changed = int(np.count_nonzero(fractions != initial[name]))
            maximum = float(np.max(abs(fractions - initial[name])))
            check(label + " occupied fractions " + name, np.all((fractions >= 0) & (fractions <= 1))
                  and changed == row["hfac_changes"][name]["changed_cells"] and maximum == row["hfac_changes"][name]["maximum_absolute_change"],
                  dict(changed_cells=changed, maximum_absolute_change=maximum))
        check(label + " independently clipped spherical regions", np.allclose(areas, geometry["regions"], rtol=1e-12, atol=.01))
        volume = geometry["area_t"][2:-2, 2:-2, None] * geometry["dzt"] * geometry["hfacT"][2:-2, 2:-2]
        inventory = np.array([np.sum(volume.astype(np.longdouble) * tracers[name][2:-2, 2:-2]) for name in ("temp", "salt")])
        check(label + " independent initial physical remap budget", np.isclose(volume.sum(), native_volume.sum(), rtol=1e-12, atol=1)
              and np.allclose(inventory, native_inventory, rtol=1e-12, atol=1)
              and np.allclose(inventory, record["initial_inventories"], rtol=1e-12, atol=1))
        profiles = namespace["profiles"](state, areas)
        score = float(np.mean(((profiles - target) / np.array([.05, .02])[:, None, None])**2))
        check(label + " independent physical profiles and score", np.allclose(profiles, row["profiles"], rtol=1e-12, atol=1e-10)
              and np.isclose(score, row["value"], rtol=1e-10, atol=1e-9))
        improvement = 1 - score / baseline["value"]
        check(label + " unchanged scientific target classification", bool(improvement >= .05) == row["original_five_percent_target_passes"]
              and np.isclose(improvement, row["relative_improvement_from_original_zero"], rtol=1e-10, atol=1e-10))
        prediction = gradient * (row["coordinate"] - .05)
        check(label + " native prediction retained without invented gate", prediction == row["native_predicted_score_change"]
              and row["value"] - linearization["value"] == row["score_change_from_linearization"])
        wet_salinity = state["salt"][..., int(state["tau"])][state["maskT"].astype(bool)]
        check(label + " finite positive salinity and daily monitors", np.all(wet_salinity > 0) and np.all(record["minimum_wet_salinity"] > 0)
              and all(np.isfinite(record[name]).all() for name in ("CFL", "profiles", "physical_volume", "inventories", "K33_column", "minimum_wet_salinity"))
              and record["CFL"].max() <= .5 and np.all(record["physical_volume"] > 0))
        tau = int(state["tau"])
        u = np.max(abs(state["u"][2:-2, 2:-2, :, tau]) * state["maskU"][2:-2, 2:-2] / (state["cost"][None, 2:-2, None] * state["dxt"][2:-2, None, None]))
        v = np.max(abs(state["v"][2:-2, 2:-2, :, tau]) * state["maskV"][2:-2, 2:-2] / state["dyt"][None, 2:-2, None])
        width = state["dzt"] * np.where(state["maskT"][2:-2, 2:-2], state["hfacT"][2:-2, 2:-2], 1)
        w = np.max(abs(state["w"][2:-2, 2:-2, :, tau]) * state["maskW"][2:-2, 2:-2] / width)
        check(label + " independent endpoint CFL", np.allclose([max(u, v) * 86400, w * 86400], record["CFL"][-1], rtol=1e-12, atol=1e-12))
        check(label + " original zero controls and monthly forcing data", all(np.count_nonzero(state[name]) == 0 for name in frozen["zero_control_fields"])
              and all(np.array_equal(state[name], initial[name]) for name in ("qnet", "qnec", "sss_clim", "sst_clim", "taux", "tauy")))
        check(label + " exact daily schedule shape and phase", record["convective"].shape == (30, 94, 44, 15) and record["ice"].shape == (30, 94, 44)
              and np.array_equal(record["pre_step_time"], np.arange(30) * 86400)
              and np.array_equal(record["pre_step_tau"], [1, 2, 0] * 10))
        changed = (record["convective"] != base_masks["convective"])[:, 2:-2, 2:-2, :-1] & record["wet_internal"][None]
        ice_changed = (record["ice"] != base_masks["ice"])[:, 2:-2, 2:-2]
        check(label + " independent complete activity differences", int(changed.sum()) == row["changed_activity"]["convection_changed_interface_steps"]
              and int(ice_changed.sum()) == row["changed_activity"]["ice_changed_cell_steps"])
        old = int(state["taum1"])
        convective = state["Nsqr"][..., old] < 0
        check(label + " last full convection coefficient", np.array_equal(convective, record["convective"][-1])
              and np.array_equal(state["kappaH"], np.where(convective, 1., settings["kappaH_0"])))
        pre_step_seconds = float(state["time"]) - 86400
        month = int(pre_step_seconds // (30 * 86400))
        f = (pre_step_seconds - month * 30 * 86400) / (30 * 86400)
        monthly = {name: (1 - f) * state[name][..., month] + f * state[name][..., (month + 1) % 12] for name in ("qnet", "qnec", "sst_clim", "sss_clim")}
        mask = state["maskT"][..., -1]
        heat = (monthly["qnet"] + monthly["qnec"] * (monthly["sst_clim"] - state["temp"][..., -1, old])) * mask / 3991.86795711963 / settings["rho_0"]
        ice = (state["temp"][..., -1, old] * mask < -1.8) & (heat < 0)
        heat = np.where(ice, 0, heat)
        salt = 1 / (30 * 86400.) * (monthly["sss_clim"] - state["salt"][..., -1, old]) * mask * state["dzt"][-1]
        salt = np.where(ice, 0, salt) * float(initial["dzt"][-1]) / state["dzt"][-1]
        check(label + " last full ice and forcing source", np.array_equal(ice, record["ice"][-1])
              and np.allclose(heat, state["forc_temp_surface"], rtol=1e-10, atol=1e-12)
              and np.allclose(salt, state["forc_salt_surface"], rtol=1e-10, atol=1e-12))
        final_inventory = np.array([np.sum(volume.astype(np.longdouble) * state[name][2:-2, 2:-2, :, int(state["tau"])]) for name in ("temp", "salt")])
        check(label + " physical endpoint inventory and fixed volume", np.allclose(final_inventory, record["inventories"][-1], rtol=1e-12, atol=1)
              and np.allclose(record["physical_volume"], volume.sum(), rtol=1e-12, atol=1))
        check(label + " endpoint profiles and hotspot monitor", np.array_equal(record["profiles"][-1], row["profiles"])
              and np.array_equal(record["K33_column"][-1], state["K_33"][80, 12]))
        rows.append(dict(label=label, coordinate=row["coordinate"], independent_score=score, original_score=row["value"],
                         relative_improvement_from_original_zero=improvement, original_five_percent_target_passes=bool(improvement >= .05),
                         actual_score_change_from_linearization=score - linearization["value"], native_predicted_score_change=prediction,
                         initial_inventory_relative_errors=np.asarray((inventory - native_inventory) / np.maximum(abs(native_inventory), 1), dtype=float).tolist(),
                         forced_inventory_changes_K_m3_gkg_m3=np.asarray(final_inventory - inventory, dtype=float).tolist()))
    RESULT.update(status="passed", producer=ref(__file__), specification=ref(SPEC), study=spec["study"], study_guard=spec["study_guard"],
                  endpoints=rows, resource_budget=guard["resource_budget"], seconds=time.perf_counter() - started,
                  new_ocean_steps=0, new_AD_calls=0, optimizer_calls=0, fitted_point_validation_performed=False,
                  representation_scope="Changed occupied fractions represent moving vertical levels within unchanged physical ht/hu/hv and topology. These are valid native grid bounds, not excavation or an altered physical domain. Initial tracer-volume inventories are conserved under the original1e-12 criterion.",
                  monitor_scope="All saved complete convection/ice schedules are directly compared. Last full native coefficient/ice/actualforcing source and endpoint inventory are independently reconstructed. Intermediate actualkappa/forcing and dailyCFL/inventories remain producer hardassert/monitor evidence; full intermediate rawfields were not archived. No falsely independent reconstruction is claimed for those quantities.",
                  inventory_scope="Initial remap conservation and endpoint physical inventories are independently verified. Forced trajectory inventory changes are reported as open heat-equivalent temperature/salt ledgers, with no closed energy or full heat/salt budget claim.",
                  scope=spec["scope"])


if __name__ == "__main__":
    assert not OUTPUT.exists(), "Preserve earlier evidence"
    try:
        run()
    except Exception as error:
        RESULT.update(status="failed", error=repr(error), traceback=traceback.format_exc())
    OUTPUT.write_text(json.dumps(RESULT, indent=2) + "\n")
    print(json.dumps(dict(status=RESULT["status"], checks=len(RESULT["checks"]))))
