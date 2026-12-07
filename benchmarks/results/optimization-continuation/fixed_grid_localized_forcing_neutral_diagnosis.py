"""Reconstruct forcing activity and neutral tensors from localized grid archives."""

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "fixed-grid-localized-forcing-neutral-diagnosis-specification.json"
OUTPUT = ROOT / "fixed-grid-localized-forcing-neutral-diagnosis.json"


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


def forcing(temperature, salinity, seconds, mask, monthly, rho0):
    phase = (seconds % (360 * 86400)) / (30 * 86400)
    month = int(np.floor(phase))
    weight = phase - month
    values = {name: (1 - weight) * data[..., month] + weight * data[..., (month + 1) % 12]
              for name, data in monthly.items()}
    heat_watts = (values["qnet"] + values["qnec"] * (values["sst_clim"] - temperature)) * mask
    active = (temperature * mask < -1.8) & (heat_watts < 0)
    heat = heat_watts / (3991.86795711963 * rho0)
    salt = 50 / (30 * 86400) * (values["sss_clim"] - salinity) * mask
    return active, np.where(active, 0, heat), np.where(active, 0, salt), heat, salt


def native_lanes(data, slot, drt_fun, drs_fun):
    """Return the same eight internal K33 gradients and occupied eligibility."""
    temperature, salinity = data["temp"][..., slot], data["salt"][..., slot]
    drt = drt_fun(salinity, temperature, abs(data["zt"])) * data["maskT"]
    drs = drs_fun(salinity, temperature, abs(data["zt"])) * data["maskT"]
    tz, sz, tx, sx, ty, sy = [np.zeros_like(temperature) for _ in range(6)]
    tz[..., :-1] = data["maskW"][..., :-1] * np.diff(temperature, axis=2) / data["dzw"][:-1]
    sz[..., :-1] = data["maskW"][..., :-1] * np.diff(salinity, axis=2) / data["dzw"][:-1]
    dx = data["dxu"][:-1, None, None] * data["cost"][None, :, None]
    tx[:-1] = data["maskU"][:-1] * np.diff(temperature, axis=0) / dx
    sx[:-1] = data["maskU"][:-1] * np.diff(salinity, axis=0) / dx
    ty[:, :-1] = data["maskV"][:, :-1] * np.diff(temperature, axis=1) / data["dyu"][None, :-1, None]
    sy[:, :-1] = data["maskV"][:, :-1] * np.diff(salinity, axis=1) / data["dyu"][None, :-1, None]
    wet = data["maskW"][2:-2, 2:-2, :-1].astype(bool)
    lanes = []
    for kr in range(2):
        z = slice(kr, -1 + kr or None)
        dt, ds = drt[2:-2, 2:-2, z], drs[2:-2, 2:-2, z]
        vertical = dt * tz[2:-2, 2:-2, :-1] + ds * sz[2:-2, 2:-2, :-1]
        for direction in ("x", "y"):
            for neighbor in range(2):
                if direction == "x":
                    index = (slice(1 + neighbor, -3 + neighbor), slice(2, -2), z)
                    horizontal = dt * tx[index] + ds * sx[index]
                    fraction = data["hfacU"][index]
                else:
                    index = (slice(2, -2), slice(1 + neighbor, -3 + neighbor), z)
                    horizontal = dt * ty[index] + ds * sy[index]
                    fraction = data["hfacV"][index]
                lanes.append(dict(direction=direction, vertical_quadrature=kr, neighbor=neighbor,
                                  horizontal=horizontal, vertical=vertical, eligible=wet & (fraction > 0)))
    return lanes


def run():
    assert not OUTPUT.exists(), "Preserve earlier evidence"
    started = time.perf_counter()
    spec = json.loads(SPEC_PATH.read_text())
    parent = json.loads(checked(spec["parent"]).read_text())
    assert parent["status"] == "measured" and parent["diagnostic_interpretation_admitted"]
    assert parent["first_provisional_discrepancy"]["day"] == 15
    assert all(row["passed"] for row in parent["checks"])
    for source in spec["numerical_sources"].values():
        checked(source)
    prior_ice = json.loads(checked(spec["original_ice_exclusion"]).read_text())
    assert prior_ice["ice_switching_excluded_for_tested_pair"]
    loader = importlib.util.spec_from_file_location("saved_grid_quadrature_helper", checked(spec["quadrature_helper"]))
    helper = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(helper)
    drt_fun, drs_fun, eos_ast = helper.eos_derivatives(spec["numerical_sources"]["eos"])
    helper_spec = json.loads(checked(spec["quadrature_specification"]).read_text())
    observer_tree = ast.parse(checked(spec["independent_observer_source"]).read_text())
    observer_node = next(node for node in observer_tree.body if isinstance(node, ast.FunctionDef) and node.name == "profiles")
    observer_namespace = dict(np=np, spec=dict(depth_edges_m=spec["depth_edges_m"]))
    exec(compile(ast.Module(body=[observer_node], type_ignores=[]), spec["independent_observer_source"]["path"], "exec"),
         observer_namespace)
    independent_profiles = observer_namespace["profiles"]
    geometries = {}
    for label, item in parent["geometry"].items():
        with np.load(checked(item)) as archive:
            geometries[label] = {name: archive[name] for name in archive.files}
    captures = {}
    monthly = None
    for label in ("baseline", "plus", "minus"):
        item = parent["first_provisional_discrepancy"]["full_carries"][label]
        names = ["temp", "salt", "tau", "taum1", "K_iso", "K_33", "Ai_bx", "Ai_by",
                 "forc_temp_surface", "forc_salt_surface", "qnet", "qnec", "sst_clim", "sss_clim",
                 "research_heat_mean", "research_heat_seasonal", "research_salt_mean", "research_salt_seasonal"]
        with np.load(checked(item)) as archive:
            captures[label] = {name: archive[name] for name in names}
        for name in ("research_heat_mean", "research_heat_seasonal", "research_salt_mean", "research_salt_seasonal"):
            assert np.count_nonzero(captures[label][name]) == 0, (label, name)
        current_monthly = {name: captures[label][name] for name in ("qnet", "qnec", "sst_clim", "sss_clim")}
        if monthly is None:
            monthly = current_monthly
        else:
            assert all(np.array_equal(monthly[name], value) for name, value in current_monthly.items())
    frames = {(row["label"], row["step_number"]): row["arrays"] for row in parent["daily_arrays"]}
    force_rows, flux_parity, neutral_rows, operator_rows, observer_checks = [], [], [], [], []
    first_ice_change = None
    for day in range(1, 31):
        reconstructed = {}
        frame_inputs = {}
        for label in ("baseline", "plus", "minus"):
            with np.load(checked(frames[label, day])) as archive:
                names = ("input_temp", "input_salt", "pre_step_time", "pre_step_tau", "input_Nsqr",
                         "output_K_33", "output_K_iso") if day in (14, 15) else ("input_temp", "input_salt", "pre_step_time")
                frame = {name: archive[name] for name in names}
            geometry = geometries[label]
            mask = geometry["maskT"][..., -1]
            reconstructed[label] = forcing(frame["input_temp"][..., -1], frame["input_salt"][..., -1],
                                           float(frame["pre_step_time"]), mask, monthly, spec["rho_0"])
            if day in (14, 15):
                frame_inputs[label] = frame
            if day == 15:
                capture = captures[label]
                slot = int(capture["taum1"])
                assert np.array_equal(capture["temp"][..., slot], frame["input_temp"])
                assert np.array_equal(capture["salt"][..., slot], frame["input_salt"])
                assert np.array_equal(capture["K_33"], frame["output_K_33"])
                assert np.array_equal(capture["K_iso"], frame["output_K_iso"])
                errors = {}
                for field, expected in zip(("forc_temp_surface", "forc_salt_surface"), reconstructed[label][1:3]):
                    error = float(np.max(abs(capture[field] - expected)))
                    scale = float(np.max(abs(expected)))
                    passed = error <= spec["flux_atol"] + spec["flux_rtol"] * scale
                    errors[field] = dict(maximum_absolute_error=error, scale=scale, passed=passed)
                    assert passed, (label, field, errors[field])
                flux_parity.append(dict(label=label, day=day, errors=errors))
        baseline_mask = reconstructed["baseline"][0]
        row = dict(day=day, baseline_active_owned_cells=int(np.count_nonzero(baseline_mask[2:-2, 2:-2])), comparisons=[])
        for label in ("plus", "minus"):
            active, heat, salt, unmasked_heat, unmasked_salt = reconstructed[label]
            changed = active != baseline_mask
            changed_owned = changed[2:-2, 2:-2]
            count = int(np.count_nonzero(changed_owned))
            if count and first_ice_change is None:
                first_ice_change = day
            examples = []
            for i, j in np.argwhere(changed_owned)[:spec["maximum_examples"]]:
                x, y = int(i + 2), int(j + 2)
                examples.append(dict(halo_inclusive_index=[x, y], latitude_degrees=float(geometries[label]["yt"][y]),
                                     baseline_active=bool(baseline_mask[x, y]), changed_active=bool(active[x, y]),
                                     actual_heat_flux=float(heat[x, y]), actual_salt_flux=float(salt[x, y])))
            heat_switch = heat - np.where(baseline_mask, 0, unmasked_heat)
            salt_switch = salt - np.where(baseline_mask, 0, unmasked_salt)
            regions = geometries[label]["regions"]
            regional = []
            for region in range(2):
                regional.append(dict(region=region,
                                     direct_heat_inventory_change_K_m3=float(spec["dt_tracer"] * np.sum(
                                         regions[region] * heat_switch[2:-2, 2:-2])),
                                     direct_salt_inventory_change_gkg_m3=float(spec["dt_tracer"] * np.sum(
                                         regions[region] * salt_switch[2:-2, 2:-2]))))
            row["comparisons"].append(dict(label=label, changed_owned_cells=count, examples=examples,
                                           changed_mask_inventory_partition=regional))
        force_rows.append(row)
        if day in (14, 15):
            raw = {}
            for label in ("baseline", "plus", "minus"):
                frame = frame_inputs[label]
                data = dict(geometries[label], temp=frame["input_temp"][..., None],
                            salt=frame["input_salt"][..., None], K_iso=frame["output_K_iso"],
                            K_33=frame["output_K_33"])
                if day == 15:
                    data.update(Ai_bx=captures[label]["Ai_bx"], Ai_by=captures[label]["Ai_by"])
                metrics = helper.neutral_boundary(data, 0, (drt_fun, drs_fun), helper_spec, day == 15)
                rebuilt = native_lanes(data, 0, drt_fun, drs_fun)
                assert len(rebuilt) == len(metrics["K33_quadrature_lanes"]) == 8
                for lane, summary in zip(rebuilt, metrics["K33_quadrature_lanes"]):
                    assert int(np.count_nonzero(lane["eligible"] & (lane["vertical"] < 0))) == summary["stable_points"]
                raw[label] = rebuilt
                neutral_rows.append(dict(day=day, label=label, metrics=metrics))
                if day == 15:
                    # Day15 incoming fields are the day14 endpoint. The full
                    # captured carry also retains the actual day15 endpoint.
                    for observation_day, tracers, observation_slot in (
                        (14, dict(temp=frame["input_temp"][..., None], salt=frame["input_salt"][..., None]), 0),
                        (15, captures[label], int(captures[label]["tau"])),
                    ):
                        observation_data = dict(geometries[label], temp=tracers["temp"], salt=tracers["salt"],
                                                tau=np.asarray(observation_slot))
                        rebuilt_profiles = independent_profiles(observation_data, geometries[label]["regions"])
                        recorded_profiles = np.asarray(parent["daily"][observation_day - 1]["profiles"][label])
                        passed = bool(np.allclose(rebuilt_profiles, recorded_profiles,
                                                  rtol=spec["native_primal_rtol"], atol=spec["native_primal_atol"]))
                        observer_checks.append(dict(day=observation_day, label=label, passed=passed,
                                                    maximum_absolute_error=float(np.max(abs(rebuilt_profiles - recorded_profiles)))))
                        assert passed, observer_checks[-1]
            for label in ("plus", "minus"):
                comparisons = []
                for baseline, changed in zip(raw["baseline"], raw[label]):
                    assert np.array_equal(baseline["eligible"], changed["eligible"])
                    eligible = baseline["eligible"]
                    sign_changes = eligible & ((baseline["vertical"] < 0) != (changed["vertical"] < 0))
                    comparisons.append(dict(direction=baseline["direction"], vertical_quadrature=baseline["vertical_quadrature"],
                                             neighbor=baseline["neighbor"], changed_stable_points=int(np.count_nonzero(sign_changes))))
                operator_rows.append(dict(day=day, label=label, comparisons=comparisons))
    result = dict(status="measured", producer=ref(__file__), specification=ref(SPEC_PATH), parent=spec["parent"],
                  original_ice_exclusion=spec["original_ice_exclusion"], day15_native_flux_parity=flux_parity,
                  first_conditional_ice_mask_difference_day=first_ice_change, conditional_ice_activity=force_rows,
                  neutral_boundary_metrics=neutral_rows, neutral_activity_comparisons=operator_rows,
                  independent_observation_primal_at_onset=observer_checks,
                  extracted_EOS_AST_sha256=eos_ast, new_model_steps=0, new_AD_calls=0,
                  original_admission_promoted=False, scope=spec["scope"], seconds=time.perf_counter() - started)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status=result["status"], output=str(OUTPUT),
                         first_conditional_ice_mask_difference_day=first_ice_change, seconds=result["seconds"])))


if __name__ == "__main__":
    run()
