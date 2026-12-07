"""Reconstruct the archived Southern neutral tensor and its local input response."""

import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "fixed-grid-hotspot-neutral-diagnosis-specification.json"
OUTPUT = ROOT / "fixed-grid-hotspot-neutral-diagnosis.json"
PARTIAL = {}


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]
    return Path(item["path"])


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


def save(stage):
    PARTIAL["stage"] = stage
    OUTPUT.write_text(json.dumps(serial(PARTIAL), indent=2, allow_nan=False) + "\n")


def evaluate(data, drt, drs, spec, frozen=None):
    """Scalar transcription of eight native K33 lanes and explicit vertical flux."""
    rows, totals = [], []
    x = y = 1
    for k in range(len(data["dzt"]) - 1):
        lanes = []
        total = 0.0
        flux = dict(temp=0.0, salt=0.0)
        for kr in range(2):
            z = k + kr
            t, s = data["temp"][x, y, z], data["salt"][x, y, z]
            # All archived tracer centers are below zero; pressure is -zt.
            rt = drt(s, t, -data["zt"][z]) * data["maskT"][x, y, z]
            rs = drs(s, t, -data["zt"][z]) * data["maskT"][x, y, z]
            vt = rt * (data["temp"][x, y, k + 1] - data["temp"][x, y, k]) * data["maskW"][x, y, k] / data["dzw"][k]
            vs = rs * (data["salt"][x, y, k + 1] - data["salt"][x, y, k]) * data["maskW"][x, y, k] / data["dzw"][k]
            v = vt + vs
            for direction in ("x", "y"):
                for neighbor in range(2):
                    edge = neighbor
                    if direction == "x":
                        left, right = (edge, y, z), (edge + 1, y, z)
                        spacing = data["dxu"][edge] * data["cost"][y]
                        mask, fraction = data["maskU"][edge, y, z], data["hfacU"][edge, y, z]
                        metric = data["dxu"][edge] / (4 * data["dxt"][x])
                        fluxmetric = 1 / (4 * data["dxt"][x] * data["cost"][y])
                    else:
                        left, right = (x, edge, z), (x, edge + 1, z)
                        spacing = data["dyu"][edge]
                        mask, fraction = data["maskV"][x, edge, z], data["hfacV"][x, edge, z]
                        metric = data["cosu"][edge] * data["dyu"][edge] / (4 * data["dyt"][y] * data["cost"][y])
                        fluxmetric = data["cosu"][edge] / (4 * data["dyt"][y] * data["cost"][y])
                    dt = data["temp"][right] - data["temp"][left]
                    ds = data["salt"][right] - data["salt"][left]
                    ht, hs = rt * dt * mask / spacing, rs * ds * mask / spacing
                    h = ht + hs
                    frozen_lane = None if frozen is None else frozen[k]["lanes"][len(lanes)]
                    stable = bool(np.real(v) < 0) if frozen_lane is None else frozen_lane["stable"]
                    slope = -h / (v - 1e-20) if stable else 0 * h
                    sign = float(np.sign(np.real(slope))) if frozen_lane is None else frozen_lane["slope_sign"]
                    absolute = sign * slope
                    taper = .5 * (1 + np.tanh((spec["iso_slopec"] - absolute) / spec["iso_dslope"]))
                    ai = taper * slope * data["maskW"][x, y, k]
                    weight = metric * data["K_iso"][x, y, k] * fraction
                    term = weight * taper * slope**2 * data["maskW"][x, y, k]
                    total += term
                    ft = fluxmetric * data["K_iso"][x, y, k] * fraction * ai * dt
                    fs = fluxmetric * data["K_iso"][x, y, k] * fraction * ai * ds
                    flux["temp"] += ft
                    flux["salt"] += fs
                    lanes.append(dict(direction=direction, neighbor=neighbor, kr=kr, horizontal=h, vertical=v,
                                      vertical_T=vt, vertical_S=vs, horizontal_T=ht, horizontal_S=hs,
                                      stable=stable, slope_sign=sign, slope=slope, taper=taper, Ai=ai,
                                      weight=weight, K33=term, flux_temp=ft, flux_salt=fs))
        rows.append(dict(k=k, lanes=lanes, K33=total, flux_temp=flux["temp"], flux_salt=flux["salt"]))
        totals.append(total)
    return rows



def carried_flux(data, coefficients, k):
    result = dict(temp=0.0, salt=0.0)
    x = y = 1
    for direction, field in (("x", "Ai_bx"), ("y", "Ai_by")):
        for neighbor in range(2):
            for kr in range(2):
                z, edge = k + kr, neighbor
                if direction == "x":
                    left, right = (edge, y, z), (edge + 1, y, z)
                    fraction = data["hfacU"][edge, y, z]
                    metric = 1 / (4 * data["dxt"][x] * data["cost"][y])
                else:
                    left, right = (x, edge, z), (x, edge + 1, z)
                    fraction = data["hfacV"][x, edge, z]
                    metric = data["cosu"][edge] / (4 * data["dyt"][y] * data["cost"][y])
                factor = metric * data["K_iso"][x, y, k] * fraction * coefficients[field][k, neighbor, kr]
                for tracer in result:
                    result[tracer] += factor * (data[tracer][right] - data[tracer][left])
    return np.asarray([result["temp"], result["salt"]])


def vector(rows):
    return np.asarray([[row["K33"], row["flux_temp"], row["flux_salt"]] + [lane["Ai"] for lane in row["lanes"]] for row in rows])


def run():
    assert not OUTPUT.exists(), "Preserve earlier evidence"
    start = time.perf_counter()
    spec = json.loads(SPEC.read_text())
    PARTIAL.update(status="running", producer=ref(__file__), specification=ref(SPEC), new_model_steps=0, new_AD_calls=0)
    for item in spec["numerical_sources"]:
        checked(item)
    parent = json.loads(checked(spec["parent"]).read_text())
    original = json.loads(checked(spec["original_grid"]).read_text())
    original_sources = original["provenance"]["source_sha256"]
    assert len(original_sources) == 139
    for name, digest in original_sources.items():
        assert ref(Path(spec["repository"]) / name)["sha256"] == digest, name
        assert parent["provenance"]["source_sha256"][name] == digest, name
    extensions = {name: digest for name, digest in parent["provenance"]["source_sha256"].items() if name not in original_sources}
    assert extensions == spec["manifest_extensions"]
    PARTIAL["source_compatibility"] = dict(original_hashes_verified=139, manifest_extensions=extensions, whole_maps_identical=False)
    observer = json.loads(checked(spec["observer_split"]).read_text())
    assert parent["status"] == observer["status"] == "measured"
    loader = importlib.util.spec_from_file_location("hotspot_eos", checked(spec["eos_helper"]))
    helper = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(helper)
    drt, drs, eos_ast = helper.eos_derivatives(spec["eos_source"])
    names = ("temp", "salt", "dxt", "dxu", "dyt", "dyu", "zt", "dzt", "dzw", "cost", "cosu",
             "maskT", "maskU", "maskV", "maskW", "hfacU", "hfacV", "K_iso")
    x, y = spec["column_index"]
    data, captured, checks = {}, {}, []
    captures = parent["first_provisional_discrepancy"]["full_carries"]
    for label in ("baseline", "plus", "minus", "baseline_tangent"):
        with np.load(checked(captures[label])) as archive:
            slot = int(archive["taum1"]) if label != "baseline_tangent" else incoming_slot
            if label == "baseline":
                incoming_slot = slot
            selected = {name: archive[name] if name in archive.files else np.zeros_like(data["baseline"][name])
                        for name in names}
            tensors = {name: archive[name][x, y] for name in ("K_33", "Ai_bx", "Ai_by", "dtemp_iso", "dsalt_iso")}
            tensors.update(temp_output=archive["temp"][x, y, :, int(archive["tau"]) if label != "baseline_tangent" else output_slot],
                           salt_output=archive["salt"][x, y, :, int(archive["tau"]) if label != "baseline_tangent" else output_slot])
            if label == "baseline":
                output_slot = int(archive["tau"])
        if label != "baseline_tangent":
            frame = next(row["arrays"] for row in parent["daily_arrays"] if row["label"] == label and row["step_number"] == 15)
            with np.load(checked(frame)) as archive:
                for name in ("temp", "salt"):
                    passed = np.array_equal(selected[name][..., slot], archive["input_" + name])
                    checks.append(dict(label=label, field=name, old_slot=slot, global_input_bitwise=bool(passed)))
                    assert passed, checks[-1]
        for name in ("temp", "salt"):
            selected[name] = selected[name][..., slot]
        local = {}
        for name, value in selected.items():
            if label == "baseline_tangent" and name in ("maskT", "maskU", "maskV", "maskW"):
                local[name] = value.copy()
            elif value.ndim == 3:
                local[name] = value[x - 1:x + 2, y - 1:y + 2].copy()
            elif name in ("dxt", "dxu"):
                local[name] = value[x - 1:x + 2].copy()
            elif name in ("dyt", "dyu", "cost", "cosu"):
                local[name] = value[y - 1:y + 2].copy()
            else:
                local[name] = value.copy()
        data[label], captured[label] = local, tensors
    assert np.all(data["baseline"]["zt"] < 0)
    PARTIAL.update(old_slot_global_parity=checks, recovered_input_tangent=True, extracted_EOS_AST_sha256=eos_ast)
    save("old-slot-verified")
    real = {label: evaluate(data[label], drt, drs, spec) for label in ("baseline", "plus", "minus")}
    baseline = data["baseline"]
    tangent = data["baseline_tangent"]
    assert all(np.count_nonzero(tangent[name]) == 0 for name in ("maskT", "maskU", "maskV", "maskW"))
    floating = [name for name in baseline if name not in ("maskT", "maskU", "maskV", "maskW")]
    amplitude = spec["complex_amplitude"]
    complex_data = {name: value + 1j * amplitude * tangent[name] if name in floating else value for name, value in baseline.items()}
    complex_rows = evaluate(complex_data, drt, drs, spec, frozen=real["baseline"])
    product = np.imag(vector(complex_rows)) / amplitude
    coefficient_checks = []
    flux_checks = []
    native_product = np.empty_like(product)
    native_product[:, 0] = captured["baseline_tangent"]["K_33"][:-1]
    complex_coefficients = {field: captured["baseline"][field] + 1j * amplitude * captured["baseline_tangent"][field]
                            for field in ("Ai_bx", "Ai_by")}
    # Separate archived tensor products reconstruct the explicit flux product.
    for k, row in enumerate(real["baseline"]):
        native_product[k, 1:3] = np.imag(carried_flux(complex_data, complex_coefficients, k)) / amplitude
        for label in ("baseline", "plus", "minus"):
            flux = carried_flux(data[label], captured[label], k)
            flux_passed = np.allclose(flux, vector(real[label])[k, 1:3], rtol=spec["primal_rtol"], atol=spec["primal_atol"])
            flux_checks.append(dict(k=k, label=label, passed=bool(flux_passed), maximum_absolute_error=float(np.max(abs(flux - vector(real[label])[k, 1:3])))))
            assert flux_passed, flux_checks[-1]
        for index, lane in enumerate(row["lanes"]):
            field = "Ai_bx" if lane["direction"] == "x" else "Ai_by"
            native_product[k, 3 + index] = captured["baseline_tangent"][field][k, lane["neighbor"], lane["kr"]]
        for label in ("baseline", "plus", "minus"):
            expected = np.asarray([captured[label]["K_33"][k]] + [captured[label]["Ai_bx" if lane["direction"] == "x" else "Ai_by"][k, lane["neighbor"], lane["kr"]] for lane in row["lanes"]])
            actual = vector(real[label])[k, [0] + list(range(3, 11))]
            passed = np.allclose(actual, expected, rtol=spec["primal_rtol"], atol=spec["primal_atol"])
            coefficient_checks.append(dict(k=k, label=label, primal_passed=bool(passed), max_absolute_error=float(np.max(abs(actual - expected)))))
            assert passed, coefficient_checks[-1]
    coeff_indices = [0] + list(range(3, 11))
    passed = np.allclose(product[:, coeff_indices], native_product[:, coeff_indices], rtol=spec["product_rtol"], atol=spec["product_atol"])
    flux_product_passed = np.allclose(product[:, 1:3], native_product[:, 1:3], rtol=spec["product_rtol"], atol=spec["product_atol"])
    PARTIAL.update(explicit_flux_primal_checks=flux_checks,
                   explicit_flux_product_check=dict(passed=bool(flux_product_passed), maximum_absolute_error=float(np.max(abs(product[:, 1:3] - native_product[:, 1:3])))),
                   coefficient_primal_checks=coefficient_checks, local_coefficient_product=dict(passed=bool(passed), maximum_absolute_error=float(np.max(abs(product[:, coeff_indices] - native_product[:, coeff_indices])))))
    save("coefficient-products-checked")
    assert passed, PARTIAL["local_coefficient_product"]
    assert flux_product_passed, PARTIAL["explicit_flux_product_check"]
    epsilon = spec["epsilon"]
    linear = {}
    for label, sign in (("plus", 1), ("minus", -1)):
        inputs = {name: value + sign * epsilon * tangent[name] if name in floating else value for name, value in baseline.items()}
        linear[label] = evaluate(inputs, drt, drs, spec)
    base_vector = vector(real["baseline"])
    central = (vector(real["plus"]) - vector(real["minus"])) / (2 * epsilon)
    linear_central = (vector(linear["plus"]) - vector(linear["minus"])) / (2 * epsilon)
    upstream = central - linear_central
    local_curve = linear_central - product
    residual = central - product - upstream - local_curve
    assert np.max(abs(residual)) <= spec["split_atol"]
    column = []
    for k, row in enumerate(real["baseline"]):
        lanes = []
        for i, lane in enumerate(row["lanes"]):
            native = {key: float(np.imag(complex_rows[k]["lanes"][i][key])) / amplitude for key in ("horizontal", "vertical", "slope", "taper", "Ai", "K33")}
            v = float(lane["vertical"])
            vd = native["vertical"]
            lanes.append(dict(direction=lane["direction"], neighbor=lane["neighbor"], kr=lane["kr"],
                              baseline=lane, actual_plus=real["plus"][k]["lanes"][i], actual_minus=real["minus"][k]["lanes"][i],
                              linear_input_plus=linear["plus"][k]["lanes"][i], linear_input_minus=linear["minus"][k]["lanes"][i], native_input_product=native,
                              thermal_haline_cancellation_ratio=(abs(lane["vertical_T"]) + abs(lane["vertical_S"])) / max(abs(v), np.finfo(float).tiny),
                              linear_vertical_zero_control_delta=None if vd == 0 else -v / vd,
                              relative_vertical_tangent_excursion=abs(epsilon * vd) / max(abs(v), np.finfo(float).tiny)))
        column.append(dict(k=k, depth_m=float(-baseline["zt"][k]), lanes=lanes, actual={label: vector(real[label])[k] for label in real},
                           saved_native_coefficient_product=native_product[k, coeff_indices], reconstructed_product=product[k],
                           actual_central_difference=central[k], linear_input_central_difference=linear_central[k],
                           upstream_input_departure=upstream[k], local_map_finite_curvature=local_curve[k], total=central[k] - product[k]))
    net = {}
    for field in ("dtemp_iso", "dsalt_iso", "temp_output", "salt_output"):
        net[field] = dict(baseline=captured["baseline"][field], plus=captured["plus"][field], minus=captured["minus"][field],
                          native_product=captured["baseline_tangent"][field], central_difference=(captured["plus"][field] - captured["minus"][field]) / (2 * epsilon))
    PARTIAL.update(status="measured", column=column, saved_net_mixing_and_output=net, split_identity_max_absolute_error=float(np.max(abs(residual))),
                   vector_order=["K33", "explicit_flux_temp", "explicit_flux_salt"] + [f"Ai_lane_{i}" for i in range(8)],
                   explicit_flux_scope="Exact native explicit vertical K31/K32 tracer flux from incoming tracers. Implicit K33 flux cannot be reconstructed as native from the post-full-step endpoint; net archived dtracer_iso is reported separately.",
                   tangent_scope="Archived endpoint old tau (taum1) is bitwise the incoming day15 T/S globally in all three primals. The same saved native carry-tangent slot therefore supplies incoming T/S derivatives. Earlier reports declaring these unavailable were incorrect; original reports remain preserved.",
                   split_scope="Central F(actual inputs) minus DF(base)[native input tangent] equals central F(base +/- epsilon*tangent) minus DF(base)[tangent], plus central actual-minus-linear-input response. The former is local map finite curvature along the native tangent; the latter contains upstream nonlinear input response. This finite identity is not a unique causal split or wrong-AD proof.",
                   seconds=time.perf_counter() - start, environment=dict(python=platform.python_version(), numpy=np.__version__), original_admission_promoted=False, mechanism_causally_isolated=False)
    save("complete")
    print(json.dumps(dict(status="measured", seconds=PARTIAL["seconds"], output=str(OUTPUT))))


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        if PARTIAL:
            PARTIAL.update(status="failed", error=repr(error), traceback=traceback.format_exc())
            save("failed")
        raise
