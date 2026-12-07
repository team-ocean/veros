"""Reconstruct the original frozen observations and verify branch transfer."""

import json
from pathlib import Path
import time

import numpy as np

from published_anchor_pressure_oracle_v1 import anchored
from published_directional_ordinary_v1 import read
from published_geometry_anchor_v1 import PAYLOAD, ROOT, sha256
from published_inverse_switch_transfer_v1 import PREFIX, reference


LD = np.longdouble


def observer(data, key, day):
    tag = f"{key}_{day}"
    depth = data["dzt"].astype(LD)
    area = data["area_t"][2:-2, 2:-2].astype(LD) * data["north"]
    volume = data["hfacT"][2:-2, 2:-2].astype(LD) * area[..., None] * depth
    temp = data[f"{tag}_temp"].astype(LD)
    salt = data[f"{tag}_salt"].astype(LD)
    denominator = np.maximum(1, volume.sum(axis=(0, 1)))
    means = [np.einsum("ijk,ijk->k", field, volume) / denominator for field in (temp, salt)]
    section = int(data["section"])
    aperture = data["hfacV"][2:-2, section].astype(LD) * depth
    width = data["dxt"][2:-2].astype(LD) * LD(data["cosu"][section])
    streamfunction = data[f"{tag}_b1"].astype(LD)
    flux = data[f"{tag}_v"].astype(LD) * aperture
    flux += (streamfunction - np.pad(streamfunction[:, :-1], ((0, 0), (1, 0)))) * data["maskV"][2:-2, section]
    flux *= (width * data["atlantic"])[:, None]
    j = section - 2
    heat = LD(data["cp"]) * LD(data["reference_density"]) * np.sum(flux * (temp[:, j] + temp[:, j + 1]) / 2)
    upper_edge = data["zt"].astype(LD) + depth / 2
    below = aperture - np.clip(upper_edge + 1000, 0, aperture)
    amoc = -np.sum(flux * below / np.maximum(aperture, LD("1e-20")))
    return np.concatenate((*means, [heat, amoc])) / data["scales"]


def fit(vectors, lanes):
    base = vectors["baseline"]
    slopes = {name: (vectors[f"{name}_slope"] - base) / LD(lanes[f"{name}_slope"][1]) for name in ("du", "dv")}
    training = LD(lanes["jump_training"][1]) * slopes["du"]
    jump = vectors["jump_training"] - base - training
    prediction = {key: LD(alpha) * slopes[field] + (jump if key.endswith("_off") else 0)
                  for key, (field, alpha) in lanes.items() if "recipient" in key}
    error = {key: estimate - (vectors[key] - base) for key, estimate in prediction.items()}
    return jump, prediction, error, training


def main(output):
    started = time.monotonic()
    names = (f"{PREFIX}-specification.json", f"{PREFIX}/native.json", f"{PREFIX}-guard.json")
    spec, raw, guard = [read(name) for name in names]
    crossing, _, _, single, lanes = reference(spec)
    assert raw["status"] == "completed_inverse_switch_transfer" and raw["anchor_fields"] == 137
    assert raw["producer_sha256"] == spec["producer_sha256"] == sha256(ROOT / "published_inverse_switch_transfer_v1.py")
    assert raw["specification_sha256"] == sha256(ROOT / names[0])
    assert not guard.get("returncode") and not guard.get("stop_reason")
    budget = guard["resource_budget"]
    assert budget["seconds"] <= spec["budget"]["timeout_seconds"]
    assert budget["sampled_peak_process_tree_mib"] <= spec["budget"]["process_memory_mib"]
    capture, (original, source, archived, path) = anchored(single)
    assert raw["runtime"] == source["runtime"] and guard["public_head"] == source["published_research_head"]
    assert guard["gpu_extension_sha256"] == source["gpu_extension_sha256"]
    payload = ROOT / PREFIX / "observations.npz"
    assert sha256(payload) == raw["payload_sha256"] and payload.stat().st_size <= spec["budget"]["maximum_payload_bytes"]
    days = [20, 30] if raw["day30_evaluated"] else [20]
    assert set(raw["lanes"]) == set(lanes) and raw["new_ocean_steps"] == 10 * len(days) * len(lanes)
    indexed = {name: i for i, name in enumerate(capture["variable_names"])}
    observations = {}
    with np.load(payload, allow_pickle=False) as data, np.load(PAYLOAD, allow_pickle=False) as anchor:
        for field in ("area_t", "hfacT", "hfacV", "maskV", "dzt", "dxt", "zt", "cosu", "kbot", "maskT", "maskW"):
            np.testing.assert_array_equal(data[field], anchor[f"leaf_{indexed[field]}"])
        lon = (anchor[f"leaf_{indexed['xt']}"][2:-2] + 180) % 360 - 180
        lat = anchor[f"leaf_{indexed['yt']}"][2:-2]
        north = ((lon > -80) & (lon < 20))[:, None] & ((lat > 15) & (lat < 65))[None, :]
        np.testing.assert_array_equal(data["north"], north)
        np.testing.assert_array_equal(data["atlantic"], (lon > -80) & (lon < 20))
        assert int(data["section"]) == np.argmin(abs(anchor[f"leaf_{indexed['yu']}"] - 26))
        initial = data["initial_observations"]
        scale_k = LD(data["scales"][spec["temperature_level"]])
        for key in lanes:
            observations[key] = {day: observer(data, key, day) for day in days}
            for day, vector in observations[key].items():
                np.testing.assert_allclose(vector, np.asarray(raw["lanes"][key][str(day)], dtype=LD), rtol=2e-12, atol=2e-12)
    original_rows = {row["day"]: np.asarray(row["reference_observations"], dtype=LD) for row in path["boundaries"]}
    np.testing.assert_array_equal(initial, original_rows[10])
    for day in days:
        np.testing.assert_allclose(observations["baseline"][day], original_rows[day], rtol=2e-12, atol=2e-12)
    level = spec["temperature_level"]
    day20_vectors = {label: row[20] for label, row in observations.items()}
    jump20, predicted20, errors20, _ = fit(day20_vectors, lanes)
    jump_k = float(jump20[level] * scale_k)
    errors = {label: float(error[level] * scale_k) for label, error in errors20.items()}
    pass20 = bool(abs(jump_k) >= spec["minimum_day20_signal_k"] and max(abs(x) for x in errors.values()) <= spec["relative_jump_tolerance"] * abs(jump_k))
    assert pass20 == raw["day20_screen"]["passes"] == raw["day30_evaluated"]
    np.testing.assert_allclose(jump20[level], raw["day20_screen"]["normalized_jump"], rtol=2e-9, atol=2e-12)
    summary20 = dict(passes=pass20, north_temperature_level=level, jump_k=jump_k,
                     holdouts={key: dict(observed_change_k=float((day20_vectors[key][level]-day20_vectors["baseline"][level])*scale_k),
                                         predicted_change_k=float(value[level]*scale_k), error_k=errors[key],
                                         error_fraction_of_trained_jump=abs(errors[key]) / abs(jump_k)) for key,value in predicted20.items()})
    loss_summary = None
    if pass20:
        vectors = {key: np.concatenate((initial, row[20], row[30])) for key, row in observations.items()}
        jump, predicted, errors_full, training = fit(vectors, lanes)
        original_observations = {key: np.concatenate([np.asarray(row["reference_observations"], dtype=LD)
                                                       for row in archived["paths"][key]["boundaries"]]) for key in ("base", "truth")}
        truth = original_observations["truth"]
        scales = np.maximum(abs(truth - original_observations["base"]), LD("0.001"))
        residual = (vectors["baseline"] - truth) / scales

        def loss_change(increment):
            z = increment / scales
            return np.mean(z * (2 * residual + z))

        loss_jump = loss_change(training + jump) - loss_change(training)
        assert abs(loss_jump) > 0
        holdouts = {}
        for label, prediction in predicted.items():
            measured_loss = loss_change(vectors[label] - vectors["baseline"])
            predicted_loss = loss_change(prediction)
            ratio = abs(predicted_loss - measured_loss) / abs(loss_jump)
            field_error = np.linalg.norm(errors_full[label] / scales) / np.linalg.norm(jump / scales)
            holdouts[label] = dict(predicted_loss_change=float(predicted_loss), measured_loss_change=float(measured_loss),
                                   error_fraction_of_trained_loss_jump=float(ratio),
                                   whitened_response_error_fraction_of_trained_jump=float(field_error),
                                   passes=bool(ratio <= spec["relative_jump_tolerance"]))
        loss_summary = dict(holdouts=holdouts, passes=all(row["passes"] for row in holdouts.values()), training_jump=float(loss_jump),
                            original_zero_control_scale_count=len(scales))
    result = dict(status="independently_verified_inverse_switch_transfer", day20=summary20, day30=loss_summary,
                  guarded_seconds=budget["seconds"], linked_cache_and_pressure_seconds=crossing["linked_cache_and_pressure_seconds"] + budget["seconds"],
                  native_steps=raw["new_ocean_steps"], native_products=0, sampled_peak_process_tree_mib=budget["sampled_peak_process_tree_mib"],
                  sources={name: sha256(ROOT / name) for name in (*names, spec["crossing"], spec["loss_partition"], f"{PREFIX}/observations.npz")},
                  verifier_sha256=sha256(Path(__file__)), seconds=time.monotonic()-started,
                  scope="Held-out momentum perturbations on the fixed positive geometry path. Observation and loss weights are the original ones. No new geometry derivative or fit is admitted.")
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
