"""Verify the stored day-10 arrays independently of the checkpoint reader."""

import hashlib
import json
from pathlib import Path

import numpy as np

from published_directional_ordinary_v1 import read
from published_geometry_anchor_v1 import PAYLOAD, PREFIX, ROOT, evidence, sha256


def main(output):
    source_names = (
        f"{PREFIX}-specification.json", f"{PREFIX}-capture/result.json", f"{PREFIX}-capture-guard.json",
        f"{PREFIX}-restore/result.json", f"{PREFIX}-restore-guard.json",
    )
    spec, capture, capture_guard, replay, replay_guard = [read(name) for name in source_names]
    _, source, _, path = evidence(spec)
    assert capture["status"] == "matched_persistent_capture" and replay["status"] == "matched_fresh_process_replay"
    assert capture["lane"] == "capture" and replay["lane"] == "restore"
    assert all(guard.get("returncode", 0) == 0 and guard["public_head"] == source["published_research_head"]
               and guard["gpu_extension_sha256"] == source["gpu_extension_sha256"] for guard in (capture_guard, replay_guard))
    for row in (capture, replay):
        assert row["producer_sha256"] == spec["producer_sha256"] == sha256(ROOT / "published_geometry_anchor_v1.py")
        assert row["specification_sha256"] == sha256(ROOT / source_names[0])
        assert row["new_ocean_steps"] == spec["budget"]["native_steps_per_worker"]
    assert capture["payload"] == replay["payload"]
    assert sha256(PAYLOAD) == capture["payload"]["sha256"] and PAYLOAD.stat().st_size == capture["payload"]["bytes"]
    fields = capture["variable_names"]
    assert len(fields) == len(set(fields)) == 137
    expected = next(frame["field_digests"] for frame in path["boundaries"] if frame["day"] == spec["anchor_day"])
    hashes = {}
    with np.load(PAYLOAD, allow_pickle=False) as archive:
        leaf_count = len(capture["schema"])
        assert leaf_count == len(archive.files) and leaf_count >= len(fields) + 2
        assert archive.files == [f"leaf_{i}" for i in range(leaf_count)]
        for i, (shape, dtype) in enumerate(capture["schema"]):
            leaf = archive[f"leaf_{i}"]
            assert (list(leaf.shape), leaf.dtype.str) == (shape, dtype)
            if i < len(fields):
                hashes[fields[i]] = hashlib.sha256(np.ascontiguousarray(leaf)).hexdigest()
        assert int(archive[f"leaf_{leaf_count - 2}"]) == 0 and int(archive[f"leaf_{leaf_count - 1}"]) == -1
    assert hashes == expected
    assert capture["anchor_bitwise_fields"] == replay["anchor_bitwise_fields"] == replay["target_bitwise_fields"] == len(fields)
    result = dict(status="verified_fresh_process_geometry_anchor",
                  days=(spec["anchor_day"], spec["target_day"]), original_field_hashes_matched=len(fields),
                  saved_array_leaves=leaf_count, saved_diagnostic_leaves=leaf_count-len(fields)-2,
                  native_steps=capture["new_ocean_steps"] + replay["new_ocean_steps"],
                  fresh_worker_steps=replay["new_ocean_steps"], payload=capture["payload"],
                  guarded_seconds=sum(g["resource_budget"]["seconds"] for g in (capture_guard, replay_guard)),
                  capture_setup_seconds=capture["setup_seconds"], capture_advance_seconds=capture["advance_seconds"],
                  capture_write_seconds=capture["checkpoint_seconds"], restore_setup_seconds=replay["setup_seconds"],
                  restore_read_seconds=replay["checkpoint_seconds"], restore_advance_seconds=replay["advance_seconds"],
                  restart_unmarked_changed_fields=capture["restart_unmarked_changed_fields"],
                  scope="One global nonstable geometry path, with the published build, exact inputs and a fresh compatible template. The standard HDF5 path is not a tested comparison.",
                  sources={name: sha256(ROOT / name) for name in source_names},
                  verifier_sha256=sha256(Path(__file__)))
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result["status"], result["original_field_hashes_matched"],
          result["payload"]["bytes"], result["guarded_seconds"])


if __name__ == "__main__":
    main(ROOT / f"{PREFIX}-decision.json")
