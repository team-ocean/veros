"""Verify the ten-day pressure differences and tracked branches from saved arrays."""

import json
from pathlib import Path
import time

import numpy as np

from published_anchor_pressure_oracle_v1 import anchored
from published_anchor_pressure_window_v1 import PREFIX, reference
from published_directional_ordinary_v1 import read
from published_geometry_anchor_v1 import PAYLOAD, ROOT, sha256


def branches(array, baseline, support, anchor_day):
    flags = (array > 0) != (baseline > 0)
    daily = np.count_nonzero(flags, axis=1)
    first = None
    if daily.any():
        day = int(np.flatnonzero(daily)[0])
        cell = int(np.flatnonzero(flags[day])[0])
        coordinates = np.argwhere(support)[cell] + np.array([2, 2, 0])
        first = dict(day=day + anchor_day + 1, index_with_halos=coordinates.tolist(),
                     baseline_margin=float(baseline[day, cell]), perturbed_margin=float(array[day, cell]))
    return dict(total_cell_days=int(daily.sum()), per_day_counts=daily.tolist(), first=first)


def main(output):
    started = time.monotonic()
    names = (f"{PREFIX}-specification.json", f"{PREFIX}/native.json", f"{PREFIX}-guard.json")
    spec, raw, guard = [read(name) for name in names]
    single, one_step, event = reference(spec)
    capture, (_, source, _, path) = anchored(single)
    assert raw["status"] == "completed_cached_pressure_window" and not guard.get("returncode") and not guard.get("stop_reason")
    assert raw["producer_sha256"] == spec["producer_sha256"] == sha256(ROOT / "published_anchor_pressure_window_v1.py")
    assert guard["public_head"] == source["published_research_head"] and raw["runtime"] == source["runtime"]
    assert guard["gpu_extension_sha256"] == source["gpu_extension_sha256"] and raw["retained_cache_sha256"] == guard["retained_entry_sha256"]
    assert raw["cache_hits"][0]["key"] == one_step["cache_hits"][0]["key"] and len(raw["cache_hits"]) == 1
    assert not raw["denied_cold_reverse_compiles"] and raw["anchor_matches"] == raw["replay_fields"] == 137
    assert raw["schedule_counts"] == spec["schedule_counts"]
    expected = next(frame["field_digests"] for frame in path["boundaries"] if frame["day"] == spec["end_day"])
    assert raw["ordinary_field_hashes"] == expected and len(expected) == 137
    budget = guard["resource_budget"]
    assert budget["seconds"] <= spec["budget"]["timeout_seconds"]
    assert budget["sampled_peak_process_tree_mib"] <= spec["budget"]["process_memory_mib"]
    payload = ROOT / PREFIX / "ordinary.npz"
    assert sha256(payload) == raw["ordinary_payload_sha256"] and payload.stat().st_size <= spec["budget"]["maximum_payload_bytes"]
    variable = {name: index for index, name in enumerate(capture["variable_names"])}
    with np.load(PAYLOAD, allow_pickle=False) as archive:
        support = {name: archive[f"leaf_{variable[name]}"][2:-2, 2:-2] for name in ("maskW", "maskT")}
        face_masks = {name: archive[f"leaf_{variable[grid]}"] for name, grid in (("du", "maskU"), ("dv", "maskV"))}
    w_support = support["maskW"]
    recipients = w_support.copy()
    recipients[..., -1] = False
    days = spec["end_day"] - single["anchor_day"]
    lr = lambda index, side, ray: f"{ray}_{index}_{side}"
    keys = ["baseline", *(lr(i, side, ray["field"]) for ray in single["rays"] for i in range(len(single["scales"])) for side in ("plus", "minus"))]
    assert set(raw["lanes"]) == set(keys) and raw["ordinary_steps"] == len(keys) * days
    assert raw["new_forward_steps"] == spec["budget"]["maximum_forward_steps"]
    assert raw["new_reverse_calls"] == days == spec["budget"]["maximum_reverse_calls"]
    rows = {}
    with np.load(payload, allow_pickle=False) as archive:
        np.testing.assert_array_equal(recipients, archive["recipients"])
        np.testing.assert_array_equal(w_support, archive["wet_w"])

        def observable(pressure):
            return sum(np.longdouble(weight) * pressure[x - 2, y - 2] for x, y, weight in single["pressure_weights"])

        data = {}
        for key in keys:
            item = {
                "tke": archive[f"{key}_tke_margin"],
                "diffusivity": archive[f"{key}_diffusivity_margin"],
                "focal": archive[f"{key}_focal"],
                "pressure": archive[f"{key}_pressure"].astype(np.longdouble),
            }
            assert item["tke"].shape == (days, recipients.sum()) and item["diffusivity"].shape == (days, w_support.sum())
            assert item["focal"].shape == (days, 2)
            assert item["pressure"].shape == w_support.shape[:2] and all(np.isfinite(value).all() for value in item.values())
            np.testing.assert_allclose(observable(item["pressure"]), raw["lanes"][key]["terminal_observation"], atol=2e-12, rtol=2e-12)
            data[key] = item
        baseline = data["baseline"]
        for day, known in event["daily_closure"][spec["published_path"]].items():
            np.testing.assert_array_equal(baseline["focal"][int(day) - single["anchor_day"] - 1], [known["tke"], known["kappaH"]])
        branch_summary = {}
        for key in keys[1:]:
            branch_summary[key] = {name: branches(data[key][name], baseline[name], mask, single["anchor_day"])
                                   for name, mask in (("tke", recipients), ("diffusivity", w_support))}
        for ray in single["rays"]:
            label, (x, y), amplitude = ray["field"], ray["face"], ray["amplitude"]
            wet = face_masks[label][x, y]
            assert wet.sum() == one_step["rows"][label]["wet_levels"]
            gradient = np.asarray(raw["gradients"][label])
            assert np.isfinite(gradient).all()
            contraction = float(amplitude * gradient[wet].sum(dtype=np.longdouble))
            tolerance = single["atol"] + single["rtol"] * abs(contraction)
            differences = []
            for i, epsilon in enumerate(single["scales"]):
                plus, minus = [data[lr(i, side, label)] for side in ("plus", "minus")]
                centered = float(observable((plus["pressure"] - minus["pressure"]) / (2 * epsilon)))
                one_sided = [float(observable(plus["pressure"] - baseline["pressure"]) / epsilon),
                             float(observable(baseline["pressure"] - minus["pressure"]) / epsilon)]
                differences.append(dict(epsilon=epsilon, centered=centered, signed_one_sided=one_sided,
                                        error_over_tolerance=abs(centered - contraction) / tolerance,
                                        plus_minus_changes={name: branches(plus[name], minus[name], mask, single["anchor_day"])["total_cell_days"]
                                                            for name, mask in (("tke", recipients), ("diffusivity", w_support))}))
            agreement = abs(differences[0]["centered"] - differences[1]["centered"]) / tolerance
            numeric_pass = all(row["error_over_tolerance"] <= 1 for row in differences) and agreement <= 0.25
            rows[label] = dict(adjoint=contraction, tolerance=tolerance, numeric_pass=numeric_pass,
                               adjacent_difference_over_tolerance=agreement, centered=differences)
        focal = {label: item["focal"].tolist() for label, item in data.items()}
    summary = dict(tke_changed_cell_days=sum(row["tke"]["total_cell_days"] for row in branch_summary.values()),
                   diffusivity_changed_cell_days=sum(row["diffusivity"]["total_cell_days"] for row in branch_summary.values()))
    result = dict(status="independently_verified_pressure_window", numerical_gate_passes=all(row["numeric_pass"] for row in rows.values()),
                  tracked_predicates_equal=not any(summary.values()), tracked_changes=summary, branch_details=branch_summary,
                  rows=rows, focal_by_day=focal, anchor_matches=137, replay_fields=137,
                  forward_steps=raw["new_forward_steps"], reverse_calls=raw["new_reverse_calls"],
                  cache_hits=raw["cache_hits"], tally=spec["schedule_counts"], peak_ram_checkpoint_bytes=raw["peak_ram_checkpoint_bytes"],
                  guarded_seconds=budget["seconds"], sampled_peak_process_tree_mib=budget["sampled_peak_process_tree_mib"],
                  linked_cache_and_pressure_seconds=one_step["linked_cache_and_pressure_seconds"] + budget["seconds"],
                  sources={name: sha256(ROOT / name) for name in (*names, spec["one_step_decision"], spec["tke_event"], f"{PREFIX}/ordinary.npz")},
                  seconds=time.monotonic() - started, verifier_sha256=sha256(Path(__file__)),
                  scope="Two old-momentum perturbations, one pressure observation and ten days from the archived positive geometry state. The signed branch comparison covers positive interior TKE recipients and TKE diffusivity exceeding the background. Neutral and other branch identities are outside its scope.")
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
