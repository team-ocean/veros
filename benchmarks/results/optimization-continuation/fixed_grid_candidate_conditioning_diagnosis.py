"""Diagnose saved candidate branch margins and last incoming neutral response."""

import hashlib
import importlib.util
import json
from pathlib import Path
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "fixed-grid-candidate-conditioning-diagnosis-specification.json"
OUTPUT = ROOT / "fixed-grid-candidate-conditioning-diagnosis.json"
RESULT = dict(status="running", checks=[])


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


def read(item):
    with np.load(checked(item)) as archive:
        return {name: archive[name] for name in archive.files}


def module(name, item):
    definition = importlib.util.spec_from_file_location(name, checked(item))
    loaded = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(loaded)
    return loaded


def check(name, condition, detail=None):
    RESULT["checks"].append(dict(name=name, passed=bool(condition), detail=detail))
    assert condition, name


def serial(value):
    if isinstance(value, dict):
        return {key: serial(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(item) for item in value]
    if isinstance(value, np.ndarray):
        return serial(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def radii(value, derivative, eligible, epsilons):
    active = eligible & (derivative != 0) & np.isfinite(derivative)
    distances = np.full(value.shape, np.inf)
    distances[active] = abs(value[active] / derivative[active])
    finite = distances[np.isfinite(distances)]
    smallest = None
    if finite.size:
        index = tuple(int(i) for i in np.unravel_index(np.argmin(distances), distances.shape))
        smallest = dict(index=list(index), control_delta=float(-value[index] / derivative[index]), value=float(value[index]), derivative=float(derivative[index]))
    return dict(exact_zero_values=int(np.count_nonzero(eligible & (value == 0))), eligible_points=int(np.count_nonzero(eligible)),
                minimum_linear_radius=smallest, radius_quantiles=None if not finite.size else np.quantile(finite, [0, .01, .1, .5]).tolist(),
                predicted_crossing_counts={str(eps): int(np.count_nonzero(distances <= eps)) for eps in epsilons})


def local(data, x, y):
    result = {}
    for name, value in data.items():
        if value.ndim == 3:
            result[name] = value[x - 1:x + 2, y - 1:y + 2].copy()
        elif name in ("dxt", "dxu"):
            result[name] = value[x - 1:x + 2].copy()
        elif name in ("dyt", "dyu", "cost", "cosu"):
            result[name] = value[y - 1:y + 2].copy()
        else:
            result[name] = value.copy()
    return result


def run():
    start = time.perf_counter()
    spec = json.loads(SPEC.read_text())
    study = json.loads(checked(spec["study"]).read_text())
    proof = json.loads(checked(spec["verification"]).read_text())
    check("verified negative primary admission", proof["status"] == "passed" and not proof["candidate_derivative_admission_passes"])
    frozen = json.loads(checked(study["specification"]).read_text())
    original = json.loads(checked(frozen["original"]).read_text())
    for name, digest in original["provenance"]["source_sha256"].items():
        assert ref(name)["sha256"] == digest, name
    geometry = read(study["candidate_geometry"])
    geometry_tangent = read(study["candidate_geometry_tangent"])
    canonical = read(study["candidate_native"]["canonical_endpoint"])
    eos = module("candidate_saved_eos", spec["eos_helper"])
    drt, drs, eos_ast = eos.eos_derivatives(spec["eos_source"])
    evaluator = module("candidate_saved_neutral", spec["neutral_evaluator"])
    settings = original["settings"]
    check("original EOS and neutral policy", settings["eq_of_state_type"] == 5 and settings["enable_neutral_nonstable_zero_slope"]
          and settings["iso_slopec"] == spec["iso_slopec"] and settings["iso_dslope"] == spec["iso_dslope"])
    check("constant original prescribed Kiso", not settings["enable_eke"] and np.all(canonical["K_iso"] == settings["K_iso_0"]))
    common_names = ("dxt", "dxu", "dyt", "dyu", "zt", "dzt", "dzw", "cost", "cosu", "maskT", "maskU", "maskV", "maskW", "hfacU", "hfacV")
    common = {name: geometry[name] for name in common_names}
    common["K_iso"] = canonical["K_iso"]
    common_tangent = {name: geometry_tangent.get(name, np.zeros_like(value)) for name, value in common.items()}
    common_tangent["K_iso"] = np.zeros_like(canonical["K_iso"])
    frames, selected = {}, set()
    wet_internal = geometry["maskW"].copy().astype(bool)
    wet_internal[:2] = wet_internal[-2:] = False
    wet_internal[:, :2] = wet_internal[:, -2:] = False
    wet_internal[..., -1] = False
    # Largest archived native coefficient sensitivity inside each observation region.
    derivative_maxima = [None, None]
    branches = []
    for day in study["daily"]:
        data = read(day["arrays"])
        if day["day"] == 30:
            last = data
        nsqr_margin = radii(data["Nsqr"], data["Nsqr_tangent"], wet_internal, spec["existing_FD_scales"])
        pre_time = float(data["pre_step_time"])
        month = int(pre_time // (30 * 86400))
        fraction = (pre_time - month * 30 * 86400) / (30 * 86400)
        monthly = {name: (1 - fraction) * canonical[name][..., month] + fraction * canonical[name][..., (month + 1) % 12] for name in ("qnet", "qnec", "sst_clim")}
        mask = geometry["maskT"][..., -1].astype(bool)
        temperature = data["temp"][..., -1]
        temperature_tangent = data["temp_tangent"][..., -1]
        heat = (monthly["qnet"] + monthly["qnec"] * (monthly["sst_clim"] - temperature)) * mask
        heat_tangent = -monthly["qnec"] * temperature_tangent * mask
        branches.append(dict(day=day["day"], Nsqr=nsqr_margin,
                             ice_temperature=radii(temperature + 1.8, temperature_tangent, mask & (heat < 0), spec["existing_FD_scales"]),
                             ice_heat=radii(heat, heat_tangent, mask & (temperature < -1.8), spec["existing_FD_scales"])))
        for region in range(2):
            owned_area = np.pad(geometry["regions"][region] > 0, ((2, 2), (2, 2)))
            sensitivity = np.where(wet_internal & owned_area[..., None], abs(data["K33_tangent"]), -1)
            point = tuple(int(i) for i in np.unravel_index(np.argmax(sensitivity), sensitivity.shape))
            value = float(sensitivity[point])
            if derivative_maxima[region] is None or value > derivative_maxima[region]["absolute_K33_tangent"]:
                derivative_maxima[region] = dict(region=region, day=day["day"], point=list(point), absolute_K33_tangent=value)
    for row in derivative_maxima:
        selected.add(tuple(row["point"]))
    old = int(canonical["taum1"])
    check("last incoming native slot globally bitwise", np.array_equal(canonical["temp"][..., old], last["temp"])
          and np.array_equal(canonical["salt"][..., old], last["salt"]) and np.array_equal(canonical["Nsqr"][..., old], last["Nsqr"]))
    raw_support = []
    for sample in study["FD"]:
        eps = sample["epsilon"]
        pair = {}
        for label, entry in sample["responses"].items():
            data = read(entry["endpoint"])
            slot = int(data["taum1"])
            pair[label] = dict(data=data, temp=data["temp"][..., slot], salt=data["salt"][..., slot], Nsqr=data["Nsqr"][..., slot])
        frames[eps] = pair
        for tracer in ("temp", "salt"):
            discrepancy = (pair["plus"][tracer] - pair["minus"][tracer]) / (2 * eps) - last[tracer + "_tangent"]
            for region in range(2):
                volume = geometry["regions"][region][..., None] * geometry["dzt"] * geometry["hfacT"][2:-2, 2:-2]
                terms = volume * discrepancy[2:-2, 2:-2]**2
                index = tuple(int(i) for i in np.unravel_index(np.argmax(terms), terms.shape))
                point = (index[0] + 2, index[1] + 2, min(index[2], geometry["dzt"].size - 2))
                if eps == spec["selection_epsilon"]:
                    selected.add(point)
                total = float(terms.sum())
                raw_support.append(dict(epsilon=eps, tracer=tracer, region=region, raw_cell_index=[index[0] + 2, index[1] + 2, index[2]],
                                        inspected_lower_interface=list(point), largest_squared_error_fraction=0 if total == 0 else float(terms[index] / total),
                                        volume_weighted_RMS=float(np.sqrt(total / np.sum(volume)))))
    check("bounded selected interfaces", 0 < len(selected) <= spec["maximum_selected_interfaces"], [list(point) for point in sorted(selected)])
    coefficients, last_baseline, last_tangent = [], {}, {}
    amplitude = spec["complex_amplitude"]
    for day in study["daily"]:
        data = read(day["arrays"])
        primal = dict(common, temp=data["temp"], salt=data["salt"])
        tangent = dict(common_tangent, temp=data["temp_tangent"], salt=data["salt_tangent"])
        for point in sorted(selected):
            x, y, k = point
            base, direction = local(primal, x, y), local(tangent, x, y)
            real = evaluator.evaluate(base, drt, drs, spec)
            complex_input = {name: value + 1j * amplitude * direction[name] if name not in ("maskT", "maskU", "maskV", "maskW") else value for name, value in base.items()}
            complex_output = evaluator.evaluate(complex_input, drt, drs, spec, frozen=real)
            product = float(np.imag(complex_output[k]["K33"]) / amplitude)
            value = float(real[k]["K33"])
            check(f"day{day['day']} point{point} native coefficient", np.isclose(value, data["K33"][point], rtol=1e-10, atol=1e-9)
                  and np.isclose(product, data["K33_tangent"][point], rtol=1e-5, atol=1e-9),
                  dict(reconstructed_K33=value, saved_K33=float(data["K33"][point]), reconstructed_product=product, saved_product=float(data["K33_tangent"][point])))
            lanes = []
            for lane, dual in zip(real[k]["lanes"], complex_output[k]["lanes"]):
                hprime, vprime, sprime = [float(np.imag(dual[name]) / amplitude) for name in ("horizontal", "vertical", "slope")]
                lanes.append(dict(direction=lane["direction"], neighbor=lane["neighbor"], kr=lane["kr"], horizontal=float(lane["horizontal"]), vertical=float(lane["vertical"]),
                                  horizontal_tangent=hprime, vertical_tangent=vprime, slope=float(lane["slope"]), slope_tangent=sprime, taper=float(lane["taper"]),
                                  K33_contribution=float(lane["K33"]), K33_contribution_tangent=float(np.imag(dual["K33"]) / amplitude),
                                  vertical_linear_zero_delta=None if vprime == 0 else float(-lane["vertical"] / vprime),
                                  horizontal_linear_zero_delta=None if hprime == 0 else float(-lane["horizontal"] / hprime),
                                  taper_width_control_scale=None if sprime == 0 else spec["iso_dslope"] / abs(sprime),
                                  vertical_cancellation_ratio=float((abs(lane["vertical_T"]) + abs(lane["vertical_S"])) / max(abs(lane["vertical"]), np.finfo(float).tiny))))
            coefficients.append(dict(day=day["day"], point=list(point), K33=value, K33_tangent=product, lanes=lanes))
            if day["day"] == 30:
                last_baseline[point], last_tangent[point] = base, direction
    finite = []
    for eps, pair in frames.items():
        for point in sorted(selected):
            x, y, k = point
            actual, linear = {}, {}
            for label, sign in (("plus", 1), ("minus", -1)):
                item = pair[label]
                values = {name: item["data"][name] for name in common_names}
                values.update(K_iso=canonical["K_iso"], temp=item["temp"], salt=item["salt"])
                actual[label] = float(evaluator.evaluate(local(values, x, y), drt, drs, spec)[k]["K33"])
                linear_values = {name: value + sign * eps * last_tangent[point][name] if name not in ("maskT", "maskU", "maskV", "maskW") else value for name, value in last_baseline[point].items()}
                linear[label] = float(evaluator.evaluate(linear_values, drt, drs, spec)[k]["K33"])
            native = next(row["K33_tangent"] for row in coefficients if row["day"] == 30 and row["point"] == list(point))
            actual_fd = (actual["plus"] - actual["minus"]) / (2 * eps)
            linear_fd = (linear["plus"] - linear["minus"]) / (2 * eps)
            upstream, curvature = actual_fd - linear_fd, linear_fd - native
            check(f"epsilon{eps} point{point} finite split", abs(actual_fd - native - upstream - curvature) <= 1e-12)
            finite.append(dict(epsilon=eps, point=list(point), reconstructed_actual_coefficients=actual, native_product=native,
                               actual_coefficient_FD=actual_fd, linear_input_coefficient_FD=linear_fd, upstream_input_departure=upstream, local_map_finite_curvature=curvature))
    RESULT.update(status="measured", producer=ref(__file__), specification=ref(SPEC), study=spec["study"], branches=branches,
                  largest_archived_native_K33_sensitivities=derivative_maxima, day30_incoming_raw_support=raw_support,
                  selected_interfaces=[list(point) for point in sorted(selected)], coefficient_products=coefficients, day30_reconstructed_finite_splits=finite,
                  extracted_EOS_AST_sha256=eos_ast, seconds=time.perf_counter() - start, new_model_steps=0, new_AD_calls=0,
                  additional_ocean_scales_authorized=False, mechanism_causally_isolated=False, scope=spec["scope"])


if __name__ == "__main__":
    assert not OUTPUT.exists(), "Preserve earlier evidence"
    try:
        run()
    except Exception as error:
        RESULT.update(status="failed", error=repr(error), traceback=traceback.format_exc())
    OUTPUT.write_text(json.dumps(serial(RESULT), indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(status=RESULT["status"], checks=len(RESULT["checks"]))))
