"""Check the saved lane comparisons against the original full-carry and HDF5 replays."""

import json
import math
from pathlib import Path

from published_directional_ordinary_v1 import read
from published_geometry_hdf5_split_v1 import PREFIX, ROOT, inputs, sha256


def main(output):
    names = (f"{PREFIX}-specification.json", f"{PREFIX}/result.json", f"{PREFIX}-guard.json")
    spec, raw, guard = [read(name) for name in names]
    parent, standard, (anchor, anchor_spec, _, (_, source, _, path)) = inputs(spec)
    budget = guard["resource_budget"]
    assert guard.get("returncode", 0) == 0 and not guard.get("stop_reason")
    assert budget["seconds"] <= spec["budget"]["timeout_seconds"]
    assert budget["sampled_peak_process_tree_mib"] <= spec["budget"]["process_memory_mib"]
    assert guard["public_head"] == source["published_research_head"] and raw["runtime"] == source["runtime"]
    assert guard["gpu_extension_sha256"] == source["gpu_extension_sha256"]
    assert raw["specification_sha256"] == sha256(ROOT / names[0])
    producer = ROOT / "published_geometry_hdf5_split_v1.py"
    assert raw["producer_sha256"] == spec["producer_sha256"] == sha256(producer)
    assert raw["status"] == "completed_split_replay" and raw["new_ocean_steps"] == spec["budget"]["native_steps"]

    expected = {frame["day"]: frame["field_digests"] for frame in path["boundaries"]}
    initial = expected[anchor_spec["anchor_day"]]
    final = expected[anchor_spec["target_day"]]
    mismatches = {name for name, value in initial.items() if value != standard["day10_hashes"][name]}
    geometry = set(raw["blocks"]["geometry"])
    omitted = set(raw["blocks"]["omitted_fields"])
    assert geometry.isdisjoint(omitted) and geometry | omitted == mismatches
    assert geometry == set(parent["anchor_mismatches_in_written_fields"] + parent["additional_unmarked_fields_differing_after_read"])
    assert omitted == set(parent["unmarked_fields_changed_in_prefix_and_missing"])
    expected_initial_counts = {
        "reference": len(initial),
        "standard_hdf5": len(initial) - len(mismatches),
        "restore_geometry": len(initial) - len(omitted),
        "restore_omitted_fields": len(initial) - len(geometry),
    }
    lanes = raw["lanes"]
    assert set(lanes) == expected_initial_counts.keys()
    for label, lane in lanes.items():
        assert lane["day10_matches"] == expected_initial_counts[label] and lane["failure_code"] == 0, label
        differences = lane["day20_mismatches"]
        assert differences == sorted(set(differences)) and final.keys() >= set(differences), label
        assert lane["day20_matches"] == len(final) - len(differences), label
        assert lane["physical_fields"].keys() == {"temp", "salt", "tke", "u", "v", "w", "psi"}
        for field in lane["physical_fields"].values():
            assert 0 <= field["rms"] <= field["max_absolute"] < math.inf
        assert 0 <= lane["normalized_observation_max_absolute"] < math.inf
    assert not lanes["reference"]["day20_mismatches"]
    assert not lanes["reference"]["normalized_observation_max_absolute"]
    assert all(not field["max_absolute"] for field in lanes["reference"]["physical_fields"].values())
    assert lanes["standard_hdf5"]["day20_mismatches"] == sorted(
        name for name, digest in final.items() if digest != standard["day20_hashes"][name]
    )

    result = dict(
        status="verified_split_restart_lane_summary",
        matching_hybrids=[name for name in ("restore_geometry", "restore_omitted_fields") if not lanes[name]["day20_mismatches"]],
        native_steps=raw["new_ocean_steps"],
        native_products=0,
        guarded_seconds=budget["seconds"],
        sampled_peak_process_tree_mib=budget["sampled_peak_process_tree_mib"],
        l4_cumulative_guarded_seconds=anchor["guarded_seconds"] + parent["guarded_seconds"] + budget["seconds"],
        lanes=lanes,
        sources={name: sha256(ROOT / name) for name in (*names, spec["parent"])},
        verifier_sha256=sha256(Path(__file__)),
        scope="One matched positive geometry path and build. The verifier checks lane counts and the original control outcomes. The producer measures wet-field differences on device endpoints; endpoint arrays for the hybrid lanes are not retained.",
    )
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
