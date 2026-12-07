"""Inspect the saved day15 neutral crossing and its finite coefficient response."""

import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "fixed-grid-neutral-crossing-slice-specification.json"
OUTPUT = ROOT / "fixed-grid-neutral-crossing-slice.json"


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


def load_module(name, item):
    definition = importlib.util.spec_from_file_location(name, checked(item))
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    return module


def orientation(horizontal, vertical, spec):
    stable = vertical < 0
    slope = -horizontal / (vertical - 1e-20) if stable else 0.0
    argument = (-abs(slope) + spec["iso_slopec"]) / spec["iso_dslope"]
    taper = float(0.5 * (1 + np.tanh(argument)))
    exponent = 2 * (abs(slope) - spec["iso_slopec"]) / spec["iso_dslope"]
    if exponent >= 0:
        value = np.exp(-exponent)
        logistic_taper = float(value / (1 + value))
    else:
        logistic_taper = float(1 / (1 + np.exp(exponent)))
    return dict(stable=bool(stable), slope=float(slope), native_tanh_taper=taper,
                stable_logistic_taper=logistic_taper, Ai=float(taper * slope),
                squared_slope_taper=float(taper * slope**2))


def weight(lane, geometry, diffusivity, point):
    x, y, k = point
    neighbor, kr = lane["neighbor"], lane["vertical_quadrature"]
    if lane["direction"] == "x":
        edge = x - 1 + neighbor
        return float(geometry["dxu"][edge] * diffusivity[x, y, k]
                     * geometry["hfacU"][edge, y, k + kr] / (4 * geometry["dxt"][x]))
    edge = y - 1 + neighbor
    return float(geometry["cosu"][edge] * geometry["dyu"][edge] * diffusivity[x, y, k]
                 * geometry["hfacV"][x, edge, k + kr]
                 / (4 * geometry["dyt"][y] * geometry["cost"][y]))


def gradient_terms(lane, data, drt_fun, drs_fun, point):
    x, y, k = point
    level = k + lane["vertical_quadrature"]
    temperature, salinity = data["temp"][..., 0], data["salt"][..., 0]
    drt = float(drt_fun(salinity[x, y, level], temperature[x, y, level], abs(data["zt"][level])))
    drs = float(drs_fun(salinity[x, y, level], temperature[x, y, level], abs(data["zt"][level])))
    vertical_t = float(drt * (temperature[x, y, k + 1] - temperature[x, y, k]) / data["dzw"][k])
    vertical_s = float(drs * (salinity[x, y, k + 1] - salinity[x, y, k]) / data["dzw"][k])
    if lane["direction"] == "x":
        edge = x - 1 + lane["neighbor"]
        spacing = data["dxu"][edge] * data["cost"][y]
        delta_t = temperature[edge + 1, y, level] - temperature[edge, y, level]
        delta_s = salinity[edge + 1, y, level] - salinity[edge, y, level]
        mask = data["maskU"][edge, y, level]
    else:
        edge = y - 1 + lane["neighbor"]
        spacing = data["dyu"][edge]
        delta_t = temperature[x, edge + 1, level] - temperature[x, edge, level]
        delta_s = salinity[x, edge + 1, level] - salinity[x, edge, level]
        mask = data["maskV"][x, edge, level]
    return dict(vertical_temperature_term=vertical_t, vertical_salinity_term=vertical_s,
                vertical_cancellation_ratio=float((abs(vertical_t) + abs(vertical_s))
                                                   / max(abs(vertical_t + vertical_s), np.finfo(float).tiny)),
                horizontal_temperature_term=float(drt * delta_t * mask / spacing),
                horizontal_salinity_term=float(drs * delta_s * mask / spacing))


def run():
    assert not OUTPUT.exists(), "Preserve earlier evidence"
    started = time.perf_counter()
    spec = json.loads(SPEC_PATH.read_text())
    parent = json.loads(checked(spec["localized_study"]).read_text())
    attribution = json.loads(checked(spec["forcing_neutral_diagnosis"]).read_text())
    assert parent["status"] == attribution["status"] == "measured"
    assert parent["diagnostic_interpretation_admitted"]
    assert attribution["first_conditional_ice_mask_difference_day"] is None
    source_helper = load_module("saved_neutral_gradients", spec["gradient_helper"])
    eos_helper = load_module("saved_neutral_eos", spec["quadrature_helper"])
    drt_fun, drs_fun, eos_ast = eos_helper.eos_derivatives(spec["eos_source"])
    geometries, frames, captures, data, raw = {}, {}, {}, {}, {}
    for label in ("baseline", "plus", "minus"):
        with np.load(checked(parent["geometry"][label])) as archive:
            geometries[label] = {name: archive[name] for name in archive.files}
        item = next(row["arrays"] for row in parent["daily_arrays"] if row["label"] == label and row["step_number"] == 15)
        with np.load(checked(item)) as archive:
            frames[label] = {name: archive[name] for name in ("input_temp", "input_salt", "input_Nsqr", "output_K_iso", "output_K_33")}
        capture = parent["first_provisional_discrepancy"]["full_carries"][label]
        with np.load(checked(capture)) as archive:
            captures[label] = {name: archive[name] for name in ("K_33", "Ai_bx", "Ai_by")}
        data[label] = dict(geometries[label], temp=frames[label]["input_temp"][..., None],
                           salt=frames[label]["input_salt"][..., None], K_iso=frames[label]["output_K_iso"])
        raw[label] = source_helper.native_lanes(data[label], 0, drt_fun, drs_fun)
    changed_points = set()
    for base, plus in zip(raw["baseline"], raw["plus"]):
        changed = base["eligible"] & ((base["vertical"] < 0) != (plus["vertical"] < 0))
        if np.any(changed):
            assert base["vertical_quadrature"] == 1
            changed_points.update(tuple(int(i) for i in index) for index in np.argwhere(changed))
    assert len(changed_points) == 1, sorted(changed_points)
    interior = next(iter(changed_points))
    point = (interior[0] + 2, interior[1] + 2, interior[2])
    x, y, k = point
    tangent_ref = parent["first_provisional_discrepancy"]["full_carries"]["baseline_tangent"]
    with np.load(checked(tangent_ref)) as archive:
        tensor_tangent = {name: archive[name] for name in ("K_33", "Ai_bx", "Ai_by")}
    rows = []
    totals = {label: 0.0 for label in ("baseline", "plus", "minus")}
    geometry_partition = {label: 0.0 for label in ("plus", "minus")}
    orientation_partition = {label: 0.0 for label in ("plus", "minus")}
    for index, baseline_lane in enumerate(raw["baseline"]):
        samples = {}
        for label in ("baseline", "plus", "minus"):
            lane = raw[label][index]
            h, v = float(lane["horizontal"][interior]), float(lane["vertical"][interior])
            orient = orientation(h, v, spec)
            prefactor = weight(lane, geometries[label], frames[label]["output_K_iso"], point)
            contribution = prefactor * orient["squared_slope_taper"]
            totals[label] += contribution
            field = "Ai_bx" if lane["direction"] == "x" else "Ai_by"
            native_ai = float(captures[label][field][x, y, k, lane["neighbor"], lane["vertical_quadrature"]])
            assert np.isclose(native_ai, orient["Ai"], rtol=spec["native_primal_rtol"], atol=spec["native_primal_atol"])
            samples[label] = dict(horizontal=h, vertical=v, orientation=orient, geometry_prefactor=prefactor,
                                  K33_contribution=contribution, native_Ai=native_ai,
                                  gradient_terms=gradient_terms(lane, data[label], drt_fun, drs_fun, point))
        for label in ("plus", "minus"):
            geometry_partition[label] += ((samples[label]["geometry_prefactor"] - samples["baseline"]["geometry_prefactor"])
                                          * samples["baseline"]["orientation"]["squared_slope_taper"])
            orientation_partition[label] += (samples[label]["geometry_prefactor"]
                                             * (samples[label]["orientation"]["squared_slope_taper"]
                                                - samples["baseline"]["orientation"]["squared_slope_taper"]))
        epsilon = spec["epsilon"]
        vertical_secant = (samples["plus"]["vertical"] - samples["minus"]["vertical"]) / (2 * epsilon)
        horizontal_secant = (samples["plus"]["horizontal"] - samples["minus"]["horizontal"]) / (2 * epsilon)
        critical_delta = -samples["baseline"]["vertical"] / vertical_secant if vertical_secant else None
        limit = []
        critical_h = None
        if critical_delta is not None:
            critical_h = samples["baseline"]["horizontal"] + critical_delta * horizontal_secant
            scale = max(abs(samples[label]["vertical"]) for label in samples)
            for factor in spec["formal_vertical_limit_factors"]:
                vertical = -scale * factor
                limit.append(dict(vertical=vertical, fixed_horizontal_at_secant_critical=critical_h,
                                   values=orientation(critical_h, vertical, spec)))
        field = "Ai_bx" if baseline_lane["direction"] == "x" else "Ai_by"
        ai_tangent = float(tensor_tangent[field][x, y, k, baseline_lane["neighbor"], baseline_lane["vertical_quadrature"]])
        rows.append(dict(direction=baseline_lane["direction"], neighbor=baseline_lane["neighbor"],
                         vertical_quadrature=baseline_lane["vertical_quadrature"], samples=samples,
                         captured_native_Ai_tangent=ai_tangent,
                         finite_Ai_central_difference=(samples["plus"]["native_Ai"] - samples["minus"]["native_Ai"]) / (2 * epsilon),
                         secant_critical_control_delta=critical_delta,
                         secant_critical_coordinate=None if critical_delta is None else spec["coordinate"] + critical_delta,
                         horizontal_at_secant_critical=critical_h,
                         vertical_even_curvature=(samples["plus"]["vertical"] + samples["minus"]["vertical"]) / 2
                                                  - samples["baseline"]["vertical"],
                         horizontal_even_curvature=(samples["plus"]["horizontal"] + samples["minus"]["horizontal"]) / 2
                                                    - samples["baseline"]["horizontal"],
                         formal_stable_side_limit=limit))
    actual = {label: float(captures[label]["K_33"][point]) for label in captures}
    for label in totals:
        assert np.isclose(totals[label], actual[label], rtol=spec["native_primal_rtol"], atol=spec["native_primal_atol"])
    coefficient_tangent = float(tensor_tangent["K_33"][point])
    coefficient_responses = []
    for label, delta in (("plus", spec["epsilon"]), ("minus", -spec["epsilon"])):
        predicted = actual["baseline"] + delta * coefficient_tangent
        reconstructed_change = geometry_partition[label] + orientation_partition[label]
        assert np.isclose(reconstructed_change, actual[label] - actual["baseline"],
                          rtol=spec["native_primal_rtol"], atol=spec["native_primal_atol"])
        coefficient_responses.append(dict(label=label, actual=actual[label], linear_prediction=predicted,
                                          remainder=actual[label] - predicted,
                                          geometry_prefactor_change=geometry_partition[label],
                                          orientation_change=orientation_partition[label]))
    profile_rows = []
    scale = np.asarray([0.05, 0.02])[:, None, None]
    for day in parent["daily"]:
        baseline, plus, minus = (np.asarray(day["profiles"][label]) for label in ("baseline", "plus", "minus"))
        tangent = np.asarray(day["tangent"])
        plus_remainder = (plus - baseline - spec["epsilon"] * tangent) / scale
        minus_remainder = (minus - baseline + spec["epsilon"] * tangent) / scale
        odd = (plus_remainder - minus_remainder) / 2
        error = np.linalg.norm(odd / spec["epsilon"], axis=2)
        np.testing.assert_allclose(error, day["group_errors"], rtol=1e-12, atol=1e-14)
        profile_rows.append(dict(day=day["day"], Southern_T_S_plus_remainder=plus_remainder[:, 1].tolist(),
                                  Southern_T_S_minus_remainder=minus_remainder[:, 1].tolist(),
                                  Southern_T_S_odd_remainder=odd[:, 1].tolist(),
                                  group_errors=error.tolist()))
    baseline_inactive = all(not row["samples"]["baseline"]["orientation"]["stable"] for row in rows if row["vertical_quadrature"] == 1)
    proposal = dict(admitted=False, model_calls=0, time_step_iteration=14,
                    bottom_tensor_entries=dict(Ai_bx=[[x, y, k, neighbor, 1] for neighbor in (0, 1)],
                                               Ai_by=[[x, y, k, neighbor, 1] for neighbor in (0, 1)]),
                    Ai_ez_entries=[[x - 1, y, k + 1, 1, 0], [x, y, k + 1, 0, 0]],
                    Ai_nz_entries=[[x, y - 1, k + 1, 1, 0], [x, y, k + 1, 0, 0]],
                    baseline_inactive=baseline_inactive,
                    hypothesis="If baseline is nonstable, prescribe that baseline decision only for the identified density-gradient quadrature on step15, in all matching paired tensor entries. This can isolate the newly admitted orientation while retaining the baseline and its local tangent. It remains an attribution model, not adopted physics.",
                    caution="A stable-to-nonstable cut with nonzero horizontal gradient can have a smooth zero-taper limit. Merely freezing a true predicate can leave coefficients unchanged and would not discriminate that case. Full baseline/tangent and coefficient-effect checks are required before any model comparison.")
    result = dict(status="measured", producer=ref(__file__), specification=ref(SPEC_PATH),
                  localized_study=spec["localized_study"], forcing_neutral_diagnosis=spec["forcing_neutral_diagnosis"],
                  point=dict(halo_inclusive_index=list(point), longitude_degrees=float(geometries["baseline"]["xt"][x]),
                             latitude_degrees=float(geometries["baseline"]["yt"][y]),
                             nominal_face_depth_m=float(-geometries["baseline"]["zw"][k]),
                             physical_region_areas_m2=geometries["baseline"]["regions"][:, interior[0], interior[1]].tolist()),
                  lanes=rows, actual_K33=actual, reconstructed_K33=totals,
                  captured_native_K33_tangent=coefficient_tangent, coefficient_finite_responses=coefficient_responses,
                  profile_propagation=profile_rows, predicate_slot_ablation_proposal=proposal,
                  input_gradient_tangent_available=False,
                  tangent_scope="Saved carried Ai/K33 tangents belong to step15 coefficients and are available. "
                                "Saved tracer tangents are day15 outputs, so they cannot supply incoming day14 h/v derivatives.",
                  extracted_EOS_AST_sha256=eos_ast, new_model_steps=0, new_AD_calls=0,
                  mechanism_causally_isolated=False, original_admission_promoted=False,
                  scope=spec["scope"], seconds=time.perf_counter() - started)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status=result["status"], point=result["point"], seconds=result["seconds"])))


if __name__ == "__main__":
    run()
