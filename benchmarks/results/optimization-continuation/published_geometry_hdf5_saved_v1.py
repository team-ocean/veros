"""Verify the stored HDF5 fields and the observed restart comparison."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from published_directional_ordinary_v1 import read
from published_geometry_hdf5_v1 import PREFIX, RESTART_PATH, ROOT, PAYLOAD, inputs, sha256


def main(output):
    names = (f"{PREFIX}-specification.json", f"{PREFIX}/result.json", f"{PREFIX}-guard.json")
    spec, raw, guard = [read(name) for name in names]
    anchor, anchor_spec, capture, (_, source, _, path) = inputs(spec)
    assert raw["status"] == "completed_hdf5_comparison" and guard.get("returncode", 0) == 0
    assert guard["public_head"] == source["published_research_head"] and raw["runtime"] == source["runtime"]
    assert guard["gpu_extension_sha256"] == source["gpu_extension_sha256"]
    assert raw["producer_sha256"] == spec["producer_sha256"] == sha256(ROOT / "published_geometry_hdf5_v1.py")
    assert raw["specification_sha256"] == sha256(ROOT / names[0])
    assert sha256(PAYLOAD) == anchor["payload"]["sha256"]
    assert sha256(RESTART_PATH) == raw["hdf5"]["sha256"] and RESTART_PATH.stat().st_size == raw["hdf5"]["bytes"]

    def array_hash(array):
        return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()

    expected = {frame["day"]: frame["field_digests"] for frame in path["boundaries"]}
    anchor_day, target_day = anchor_spec["anchor_day"], anchor_spec["target_day"]
    written = raw["hdf5"]["marked_core_fields"]
    assert len(written) == len(set(written)) and expected[anchor_day].keys() >= set(written)
    leaves = {name: index for index, name in enumerate(capture["variable_names"])}
    with h5py.File(RESTART_PATH, "r") as file, np.load(PAYLOAD, allow_pickle=False) as archive:
        assert sorted(file["core"]) == written and sorted(file) == raw["hdf5"]["groups"]
        for name in written:
            array = archive[f"leaf_{leaves[name]}"]
            got = file["core"][name][()]
            assert got.shape == array.shape and got.dtype == array.dtype
            assert array_hash(got) == array_hash(array) == expected[anchor_day][name], name
    assert raw["day10_hashes"].keys() == expected[anchor_day].keys() and len(expected[anchor_day]) == 137
    day10_mismatches = sorted(name for name, hashes in raw["day10_hashes"].items() if hashes != expected[anchor_day][name])
    marked = sorted(set(day10_mismatches).intersection(written))
    omitted = sorted(set(day10_mismatches).difference(written))
    assert marked == raw["day10_marked_mismatches"]
    expected_missing = set(capture["restart_unmarked_changed_fields"])
    if raw["failure_code"]:
        assert raw["new_ocean_steps"] == raw["last_day"] - anchor_day
        outcome = "hdf5_replay_stopped"
        day20_mismatches = None
    else:
        assert raw["new_ocean_steps"] == raw["last_day"] - anchor_day == target_day - anchor_day
        assert raw["day20_hashes"].keys() == expected[target_day].keys()
        day20_mismatches = sorted(name for name, hashes in raw["day20_hashes"].items() if hashes != expected[target_day][name])
        outcome = "hdf5_endpoint_matches" if not day20_mismatches else "hdf5_endpoint_differs"
    result = dict(status="verified_hdf5_checkpoint_comparison", outcome=outcome,
                  anchor_fields=137, hdf5_core_fields_matched_before_read=len(written),
                  hdf5_anchor_fields_matched=137-len(day10_mismatches), hdf5_anchor_mismatches=day10_mismatches,
                  anchor_mismatches_in_written_fields=marked, anchor_mismatches_in_unwritten_fields=omitted,
                  unmarked_fields_changed_in_prefix_and_missing=sorted(expected_missing.intersection(omitted)),
                  additional_unmarked_fields_differing_after_read=sorted(set(omitted)-expected_missing),
                  hdf5_target_fields_matched=None if day20_mismatches is None else 137-len(day20_mismatches),
                  hdf5_target_mismatches=day20_mismatches, failure_code=raw["failure_code"],
                  recovered_fields=None if day20_mismatches is None else sorted(set(day10_mismatches)-set(day20_mismatches)),
                  new_target_mismatches=None if day20_mismatches is None else sorted(set(day20_mismatches)-set(day10_mismatches)),
                  native_steps=raw["new_ocean_steps"], native_products=0, hdf5=raw["hdf5"],
                  guarded_seconds=guard["resource_budget"]["seconds"], original_array_roundtrip_fields=anchor["original_field_hashes_matched"],
                  sources={name: sha256(ROOT / name) for name in (*names, spec["anchor"])},
                  scope="Single matched positive geometry path and build. Equality is bytewise across the model fields.",
                  verifier_sha256=sha256(Path(__file__)))
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result["outcome"], result["hdf5_core_fields_matched_before_read"], result["hdf5_anchor_fields_matched"],
          result["hdf5_target_fields_matched"], result["guarded_seconds"])


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
