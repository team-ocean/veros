"""Verify the conserved allocation and original loss from the saved intervention."""

from decimal import Decimal as D, localcontext
from pathlib import Path
import time

import numpy as np

from published_directional_ordinary_v1 import read, write
from published_geometry_anchor_v1 import PAYLOAD, ROOT, sha256
from published_inverse_recipient_intervention_v1 import PREFIX, inputs
from published_inverse_switch_transfer_saved_v1 import observer


LD = np.longdouble


def allocation(data, raw, spec):
    x, y, z = spec["focal_index"]
    focus = (x - 2, y - 2, z)
    wet = data["maskW"][2:-2, 2:-2].astype(bool)
    volume = data["area_t"][2:-2, 2:-2, None].astype(LD) * data["dzw"] * wet
    volume[..., -1] *= LD("0.5")
    assert wet[focus] and data["incoming_tke"][focus] == spec["incoming_focal_tke"]
    eligible = data["incoming_tke"] > 0
    eligible[..., -1] = True
    excluded = eligible.copy()
    excluded[focus] = False
    assert np.count_nonzero(eligible != excluded) == 1

    baseline = data["control_allocation"].astype(LD)
    excluded_allocation = data["excluded_allocation"].astype(LD)
    source = np.sum(baseline * volume)
    remaining_source = np.sum(excluded_allocation * volume)
    source_error = abs((remaining_source - source) / source)
    tolerance = spec["work_relative_tolerance"]
    assert source != 0 and source_error <= tolerance
    assert baseline[focus] != 0 and excluded_allocation[focus] == 0
    baseline_volume = np.sum(volume * eligible)
    remaining_volume = np.sum(volume * excluded)
    np.testing.assert_allclose(baseline_volume - remaining_volume, volume[focus], rtol=2e-10, atol=0)
    for values, recipients, recipient_volume in ((baseline, eligible, baseline_volume),
                                                 (excluded_allocation, excluded, remaining_volume)):
        expected = source / recipient_volume * recipients
        np.testing.assert_allclose(values, expected, rtol=tolerance, atol=0)
    assert raw["lanes"]["control"]["day17_kappa_h"] == raw["lanes"]["excluded"]["day17_kappa_h"]
    return dict(control_power=float(source), excluded_power=float(remaining_source),
                relative_power_error=float(source_error), controls_reconstructed=True,
                control_wet_recipients=int(np.count_nonzero(eligible & wet)),
                excluded_wet_recipients=int(np.count_nonzero(excluded & wet)),
                excluded_volume=float(volume[focus]), recipient_volume=float(baseline_volume),
                volume_removed_fraction=float(volume[focus] / baseline_volume),
                focal_control_work_rate=float(baseline[focus]), focal_excluded_work_rate=float(excluded_allocation[focus]))


def loss_check(spec, data, raw):
    transfer = read(spec["transfer"]["path"], spec["transfer"]["sha256"])
    counterfactual = read(spec["counterfactual"]["path"], spec["counterfactual"]["sha256"])
    parent = read("published-inverse-switch-counterfactual-v1-specification.json", counterfactual["specification_sha256"])
    inverse = read(parent["inverse"]["path"], parent["inverse"]["sha256"])
    event = read(parent["event"]["path"], parent["event"]["sha256"])
    ordinary_name = "published-inverse-ordinary-v1/result.json"
    ordinary = read(ordinary_name, inverse["sources"][ordinary_name])
    native_name = "published-inverse-switch-transfer-v1/native.json"
    training = read(native_name, transfer["sources"][native_name])
    assert not ordinary["common_derivative_possible"]
    expected = ordinary["paths"][counterfactual["affected_path"]]["boundaries"]
    branch = event["daily_closure"][counterfactual["affected_path"]]["18"]
    assert raw["lanes"]["control"]["post_allocation_tke"] == branch["tke"]
    assert raw["lanes"]["control"]["day18_kappa_h"] == branch["kappaH"]
    floor = branch["background_floor"]

    def decimal(values):
        return tuple(D(str(value)) for value in values)

    days = inverse["days"]
    lanes = {}
    for key in ("control", "excluded"):
        observations = [decimal(data["initial_observations"])]
        for day in days[1:]:
            independent = observer(data, key, day)
            reported = raw["lanes"][key]["observations"][str(day)]
            np.testing.assert_allclose(independent, np.asarray(reported, dtype=LD), rtol=2e-12, atol=2e-12)
            observations.append(decimal(reported))
        lanes[key] = sum(observations, ())
    baseline = lanes["control"]
    assert baseline == sum((decimal(row["reference_observations"]) for row in expected), ())
    trajectories = {
        label: sum((decimal(row["reference_observations"]) for row in path["boundaries"]), ())
        for label, path in ordinary["paths"].items()
    }
    truth = trajectories["truth"]
    widths = tuple(max(abs(x - y), D("0.001")) for x, y in zip(trajectories["base"], truth, strict=True))
    assert len(widths) == 96

    jumps = [D(0)] * 32
    for day in days[1:]:
        control, local, crossed = [
            decimal(training["lanes"][key][str(day)]) for key in ("baseline", "du_slope", "jump_training")
        ]
        ratio = D(parent["du_jump_alpha"]) / D(parent["du_slope_alpha"])
        jumps.extend(c - a - ratio * (p - a) for c, a, p in zip(crossed, control, local, strict=True))

    def loss(vector):
        return sum(((x - y) / width)**2 for x, y, width in zip(vector, truth, widths, strict=True)) / len(widths)

    predicted = tuple(a + j for a, j in zip(baseline, jumps, strict=True))
    measured = lanes["excluded"]
    predicted_change = loss(predicted) - loss(baseline)
    measured_change = loss(measured) - loss(baseline)
    assert abs(predicted_change - D(str(counterfactual["trained_loss_correction"]))) < D("1e-19")
    level = transfer["day20"]["north_temperature_level"]
    scale = D(str(data["scales"][level]))
    predicted_k = jumps[32 + level] * scale
    measured_k = (measured[32 + level] - baseline[32 + level]) * scale
    loss_error = abs((measured_change - predicted_change) / predicted_change)
    temperature_error = abs((measured_k - predicted_k) / predicted_k)
    cutoff = D(str(spec["relative_jump_tolerance"]))
    vector_residuals = [
        sum(((m - p) / w)**2 for m, p, w in zip(measured[i:i+32], predicted[i:i+32], widths[i:i+32], strict=True)).sqrt()
        / sum((j / w)**2 for j, w in zip(jumps[i:i+32], widths[i:i+32], strict=True)).sqrt()
        for i in (32, 64)
    ]
    ordinary_spec_name = "published-inverse-ordinary-v1-specification.json"
    ordinary_spec = read(ordinary_spec_name, inverse["sources"][ordinary_spec_name])
    rtol, atol = D(str(ordinary_spec["ordinary_rtol"])), D(str(ordinary_spec["ordinary_atol"]))
    large, small = [D(str(row["radius"])) for row in inverse["comparisons"]]
    altered = (loss(measured) - loss(trajectories["-1e-05"])) / (2 * large)
    small_difference = (loss(trajectories["3e-06"]) - loss(trajectories["-3e-06"])) / (2 * small)
    assert altered < -atol and small_difference < -atol
    low = max((center - atol) / (1 - rtol) for center in (altered, small_difference))
    high = min((center + atol) / (1 + rtol) for center in (altered, small_difference))
    original_large = (loss(baseline) - loss(trajectories["-1e-05"])) / (2 * large)
    return dict(
        focal_control_day18_kappa_h=branch["kappaH"], focal_background_kappa_h=floor,
        focal_excluded_day18_kappa_h=raw["lanes"]["excluded"]["day18_kappa_h"],
        focal_post_allocation_tke={key: row["post_allocation_tke"] for key, row in raw["lanes"].items()},
        north_temperature_day20=dict(predicted_k=float(predicted_k), measured_k=float(measured_k),
                                     relative_error=float(temperature_error), passes=temperature_error <= cutoff),
        original_loss_change=dict(predicted=float(predicted_change), measured=float(measured_change),
                                  relative_error=float(loss_error), passes=loss_error <= cutoff),
        whitened_observation_relative_residual_by_day=dict(zip(("20", "30"), map(float, vector_residuals), strict=True)),
        measured_original_loss_change_by_day={
            str(day): float(sum(((b-y)/s)**2 - ((a-y)/s)**2 for a, b, y, s in
                               zip(baseline[i:i+32], measured[i:i+32], truth[i:i+32], widths[i:i+32], strict=True)) / len(widths))
            for day, i in zip(days, (0, 32, 64), strict=True)
        },
        diagnostic_large_centered_difference=float(altered), original_small_centered_difference=float(small_difference),
        absolute_gap_reduction_fraction=float(1 - abs((altered - small_difference) / (original_large - small_difference))),
        diagnostic_interval_intersection=[float(low), float(high)] if low <= high else None,
        accounts_for_original_discrepancy=temperature_error <= cutoff and loss_error <= cutoff and low <= high,
    )


def main(output):
    started = time.monotonic()
    names = (f"{PREFIX}-specification.json", f"{PREFIX}/native.json", f"{PREFIX}-guard.json")
    spec, raw, guard = [read(name) for name in names]
    assert raw["status"] == "completed_recipient_intervention" and raw["anchor_fields"] == 137
    assert raw["specification_sha256"] == sha256(ROOT / names[0])
    assert raw["producer_sha256"] == spec["producer_sha256"] == sha256(ROOT / "published_inverse_recipient_intervention_v1.py")
    assert not guard.get("returncode") and not guard.get("stop_reason")
    budget = guard["resource_budget"]
    assert budget["seconds"] <= spec["budget"]["timeout_seconds"]
    assert budget["sampled_peak_process_tree_mib"] <= spec["budget"]["process_memory_mib"]
    assert raw["new_ocean_steps"] == spec["budget"]["maximum_native_steps"]
    capture, (_, source, _, _) = inputs(spec)
    assert raw["runtime"] == source["runtime"] and guard["public_head"] == source["published_research_head"]
    assert guard["gpu_extension_sha256"] == source["gpu_extension_sha256"]
    payload = ROOT / PREFIX / "observations.npz"
    assert sha256(payload) == raw["payload_sha256"] and payload.stat().st_size <= spec["budget"]["maximum_payload_bytes"]
    indexed = {name: i for i, name in enumerate(capture["variable_names"])}
    with np.load(payload, allow_pickle=False) as data, np.load(PAYLOAD, allow_pickle=False) as anchor:
        geometry = ("area_t", "hfacT", "hfacV", "maskV", "dzt", "dxt", "zt", "cosu", "kbot", "maskT", "maskW", "dzw")
        for field in geometry:
            np.testing.assert_array_equal(data[field], anchor[f"leaf_{indexed[field]}"])
        lon = (anchor[f"leaf_{indexed['xt']}"][2:-2] + 180) % 360 - 180
        lat = anchor[f"leaf_{indexed['yt']}"][2:-2]
        np.testing.assert_array_equal(data["north"], ((lon > -80) & (lon < 20))[:, None] & ((lat > 15) & (lat < 65))[None, :])
        np.testing.assert_array_equal(data["atlantic"], (lon > -80) & (lon < 20))
        assert int(data["section"]) == np.argmin(abs(anchor[f"leaf_{indexed['yu']}"] - 26))
        checks = allocation(data, raw, spec)
        with localcontext() as ctx:
            ctx.prec = 48
            outcome = loss_check(spec, data, raw)
    assert not output.exists()
    sources = {name: sha256(ROOT / name) for name in (*names, f"{PREFIX}/observations.npz")}
    sources.update({spec[key]["path"]: spec[key]["sha256"] for key in ("transfer", "counterfactual")})
    write(output, dict(
        status="independently_verified_recipient_intervention", sources=sources,
        verifier_sha256=sha256(Path(__file__)), allocation=checks, **outcome,
        original_gate_changed=False, new_ocean_steps=raw["new_ocean_steps"], new_ocean_products=0,
        guarded_seconds=budget["seconds"], verification_seconds=time.monotonic() - started,
    ))


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
