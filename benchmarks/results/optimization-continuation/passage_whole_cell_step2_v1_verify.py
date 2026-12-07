"""Close the first differing momentum budget and isolate one friction metric."""

import json
from pathlib import Path
import time

import numpy as np

from passage_prescribed_density_runtime_v1 import checked, ref
from passage_terminal_force_partition import LD, advection_section, depth_mean, hydrostatic_section

ROOT = Path(__file__).resolve().parent
PREFIX = "passage-whole-cell-step2-v1"


def load(item):
    with np.load(checked(item)) as saved:
        return {key: saved[key] for key in saved.files}


def friction(inputs, face, settings, *, occupied_spacing):
    """Solve the face-column backward-Euler diffusion equation directly."""
    h = inputs["hfacU"][face, 2:-2] * inputs["dzt"]
    u = inputs["u"][face, 2:-2, :, int(inputs["tau"])]
    kappa = (inputs["kappaM"][face, 2:-2] + inputs["kappaM"][face + 1, 2:-2]) / 2
    acceleration = np.zeros_like(u)
    nominal = inputs["dzw"][:-1]
    timestep = settings["dt_mom"]
    for row in range(h.shape[0]):
        layers = np.flatnonzero(h[row] > 0)
        if not len(layers):
            continue
        thickness = h[row, layers]
        spacing = (thickness[:-1] + thickness[1:]) / 2 if occupied_spacing else nominal[layers[:-1]]
        link = timestep * kappa[row, layers[:-1]] / spacing
        diagonal = thickness.copy()
        diagonal[:-1] += link
        diagonal[1:] += link
        operator = np.diag(diagonal) - np.diag(link, 1) - np.diag(link, -1)
        old = u[row, layers]
        fresh = np.linalg.solve(operator, thickness * old)
        acceleration[row, layers] = (fresh - old) / timestep
    return acceleration.astype(LD)


def prepare(lane, expected_steps):
    assert lane["steps"] == expected_steps == 2
    initial = load(lane["initial"])
    first, second = [load(item) for item in lane["outputs"]]
    return initial, {**initial, **first}, second


def terms(lane, fields, face, tolerance):
    initial, first, after = fields
    settings = lane["settings"]
    area = (first["dzt"] * first["hfacU"][face, 2:-2] * first["dyt"][2:-2, None]).astype(LD)
    wet = area > 0
    history = []
    errors = {}
    for inputs, slot_after, label in ((first, "taum1", "current"), (initial, "taup1", "previous")):
        slot = int(inputs["tau"])
        hydro = hydrostatic_section(inputs, slot, face, settings)
        advection = advection_section(inputs, slot, face)
        raw = after["du"][face, 2:-2, :, int(after[slot_after])]
        np.testing.assert_allclose((hydro + advection)[wet], raw[wet], rtol=0, atol=tolerance)
        errors[label + "_force_m_s2"] = float(np.max(np.abs((hydro + advection - raw)[wet])))
        history.append((hydro, advection))
    advection = after["du_adv"][face, 2:-2]
    np.testing.assert_allclose(history[0][1][wet], advection[wet], rtol=0, atol=tolerance)
    assert not np.any(after["du_cor"]) and not np.any(after["surface_taux"]) and not np.any(after["surface_tauy"])
    nominal = friction(first, face, settings, occupied_spacing=False)
    occupied = friction(first, face, settings, occupied_spacing=True)
    native_mixing = after["du_mix"][face, 2:-2]
    np.testing.assert_allclose(nominal[wet], native_mixing[wet], rtol=0, atol=tolerance)
    errors["implicit_diffusion_m_s2"] = float(np.max(np.abs((native_mixing - nominal)[wet])))

    ab = LD(str(settings["AB_eps"]))
    newest = LD("1.5") + ab
    oldest = LD("0.5") + ab
    surface = after["psi"][face:face+2, 2:-2, int(after["tau"])].astype(LD)
    native_terms = dict(
        hydrostatic=newest * history[0][0] - oldest * history[1][0],
        advection=newest * history[0][1] - oldest * history[1][1],
        mixing=nominal,
        surface_pressure=np.broadcast_to(-(surface[1] - surface[0])[:, None] / LD(first["dxu"][face]), area.shape) * wet)
    observed = (after["u"][face, 2:-2, :, int(after["tau"])].astype(LD) -
        first["u"][face, 2:-2, :, int(first["tau"])].astype(LD)) / settings["dt_mom"]
    np.testing.assert_allclose(sum(native_terms.values())[wet], observed[wet], rtol=0, atol=tolerance)
    errors["complete_increment_m_s2"] = float(np.max(np.abs((sum(native_terms.values()) - observed)[wet])))
    endpoint_layers = np.flatnonzero(wet.any(axis=0))
    assert endpoint_layers.size == 7
    dzw = first["dzw"][endpoint_layers[:-1]]
    heights = (first["dzt"] * first["hfacU"][face, 2:-2])[:, endpoint_layers]
    common = np.s_[:, endpoint_layers]
    return (area[common], {name: value[common] for name, value in native_terms.items()}, observed[common],
        occupied[common], {**errors, "nominal_spacing_above_bottom_m": float(dzw[0]),
            "occupied_spacing_above_bottom_m": float((heights[:, 0] + heights[:, 1]).max() / 2),
            "bottom_input_u_m_s": first["u"][face, 2:-2, endpoint_layers[0], int(first["tau"])].tolist()})


def rms(value, area):
    return float(np.sqrt(np.sum(value**2 * area) / np.sum(area)))


def compare(partial, whole):
    parea, pterm, ptotal, pfix, _ = partial
    warea, wterm, wtotal, wfix, _ = whole
    np.testing.assert_array_equal(parea, warea)
    area = parea
    total = wtotal - ptotal
    gaps = {name: wterm[name] - pterm[name] for name in pterm}
    raw_l2 = rms(total, area)
    assert raw_l2 > 0
    shear = total - depth_mean(total, area)
    norm = np.sum(shear**2 * area)
    assert norm > 0
    projected = {name: float(np.sum((component - depth_mean(component, area)) * shear * area) / norm)
        for name, component in gaps.items()}
    np.testing.assert_allclose(sum(projected.values()), 1, atol=1e-7, rtol=0)
    mixing_gap = wterm["mixing"] - pterm["mixing"]
    corrected = wterm["mixing"] - pfix
    whole_occupied_delta = wfix - wterm["mixing"]
    both_occupied_discrepancy = wfix - pfix
    return dict(increment_difference_RMS_m_s2=raw_l2, vertical_shear_difference_RMS_m_s2=rms(shear, area),
        components={name: dict(RMS_m_s2=rms(values, area),
            signed_projection_onto_shear_difference=projected[name]) for name, values in gaps.items()},
        aggregate_mixing_RMS_m_s2=rms(mixing_gap, area),
        aggregate_mixing_RMS_after_occupied_spacing_m_s2=rms(corrected, area),
        mixing_difference_after_over_before=rms(corrected, area) / rms(mixing_gap, area),
        whole_native_to_occupied_mixing_RMS_m_s2=rms(whole_occupied_delta, area),
        mixing_difference_RMS_with_occupied_spacing_on_both_m_s2=rms(both_occupied_discrepancy, area),
        total_same_rhs_RMS_after_changing_only_partial_mixing_distance_m_s2=rms(total - (pfix - pterm["mixing"]), area))


def main():
    began = time.monotonic()
    report_ref = ref(ROOT / PREFIX / "result.json")
    guard_ref = ref(ROOT / (PREFIX + "-guard.json"))
    report = json.loads(checked(report_ref).read_text())
    guard = json.loads(checked(guard_ref).read_text())
    spec = json.loads(checked(report["specification"]).read_text())
    assert report["status"] == "measured" and guard.get("status") not in ("resource_stop", "error")
    checked(spec["numerical_budget_helper"])
    assert report["AD_calls"] == report["optimization_calls"] == 0
    assert report["partial"]["settings"] == report["whole"]["settings"]
    fields = {name: prepare(report[name], spec["steps_per_realization"]) for name in ("partial", "whole")}
    vertical = {}
    for name, (initial, _, _) in fields.items():
        layers = initial["dzt"]
        edges = np.r_[-800, -800 + np.cumsum(layers)]
        np.testing.assert_array_equal(edges[1:], initial["zw"])
        centers = [edges[0] + layers[0] / 2]
        for edge in edges[1:-1]:
            centers.append(2 * edge - centers[-1])
        np.testing.assert_array_equal(np.diff(centers), initial["dzw"][:-1])
        indexes = np.flatnonzero(initial["dzw"] <= 0)
        outside = np.flatnonzero((centers <= edges[:-1]) | (centers >= edges[1:]))
        vertical[name] = dict(min_native_dzw_m=float(np.min(initial["dzw"])),
            nonpositive_dzw_indexes=indexes.tolist(), centers_outside_layers=outside.tolist(),
            above_sill_dzw_m=initial["dzw"][-7:].tolist(), metric_admissible=not (indexes.size or outside.size))
    assert vertical["partial"]["metric_admissible"] and not vertical["whole"]["metric_admissible"]
    results = {}
    for cut in spec["cuts_m"]:
        face = cut // 2500 + 1
        lanes = [terms(report[name], fields[name], face, tolerance=1e-12) for name in ("partial", "whole")]
        results[str(cut)] = dict(partial_checks=lanes[0][-1], whole_checks=lanes[1][-1], comparison=compare(*lanes))
    result = dict(status="verified_nonmonotone_whole_cell_vertical_metric", vertical_metrics=vertical, cuts=results, ordinary_steps=4,
        AD_calls=0, optimization_calls=0, report=report_ref, resource_guard=guard_ref, producer=ref(__file__),
        guarded_seconds=guard["resource_budget"]["seconds"], host_seconds=time.monotonic() - began,
        scope="Step two on saved inputs. Negative dzw makes the whole-cell run inadmissible. The independent occupied-spacing diagnostic changes only the implicit diffusion matrix on these inputs.")
    with (ROOT / (PREFIX + "-decision.json")).open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
