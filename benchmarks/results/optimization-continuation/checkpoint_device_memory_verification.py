"""Verify native device-checkpoint storage and its measured memory tradeoff."""

from pathlib import Path
import ast
import copy
import hashlib
import inspect
import json
import textwrap
import time

import numpy as np
from veros.checkpointing import CheckpointStore

root = Path(__file__).resolve().parent
output = root / "checkpoint-device-memory-verification.json"
assert not output.exists()
started = time.perf_counter()


def ref(path):
    path = Path(path)
    with path.open("rb") as stream:
        return dict(path=str(path), sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def verify(item):
    assert ref(item["path"])["sha256"] == item["sha256"]


parents, versions = [], []
for version in ("", "v2-", "v3-"):
    profiles = []
    for storage in ("host", "device"):
        path = root / (f"checkpoint-memory-{version}{storage}/result.json")
        guard_path = root / (f"checkpoint-memory-{version}{storage}-guard.json")
        report, guard = json.loads(path.read_text()), json.loads(guard_path.read_text())
        assert report["status"] == "measured" and "status" not in guard and "stop_reason" not in guard
        assert guard["resource_budget"]["available_reserve_mib"] == 1500
        assert guard["resource_budget"]["process_memory_mib"] == 2400
        for item in (report["producer"], report["snapshot"], report["checkpoint_source"]):
            verify(item)
        assert report["payload_fields"] == 137 and report["payload_bytes"] == 64229816
        assert report["checkpoint_count"] == 16 and report["bitwise_restored_fields"] == 2192
        assert report["logical_checkpoint_bytes"] == 16 * report["payload_bytes"]
        assert report["store_empty_after_drop"]
        if storage == "device":
            verify(report["controlled_override"]["generated_source"])
            expected = ast.parse(textwrap.dedent(inspect.getsource(CheckpointStore.save)))
            changed = 0
            for node in ast.walk(expected):
                if isinstance(node, ast.Assign) and ast.unparse(node.value) == "[np.array(leaf, copy=True) for leaf in jax.device_get(leaves)]":
                    node.value = ast.parse("[jax.device_put(leaf, device=device, may_alias=False) for leaf in leaves]", mode="eval").body
                    changed += 1
            assert changed == 1
            actual = ast.parse(Path(report["controlled_override"]["generated_source"]["path"]).read_text())
            assert ast.dump(expected) == ast.dump(actual)
            assert report["distinct_device_checkpoint_buffers"] == 16
        with np.load(report["snapshot"]["path"]) as arrays:
            assert set(arrays.files) == set(report["payload_hashes"])
            assert all(hashlib.sha256(arrays[name].tobytes()).hexdigest() == report["payload_hashes"][name] for name in arrays.files)
        parents.extend([ref(path), ref(guard_path)])
        profiles.append((report, guard["resource_budget"]))
    host, device = profiles
    assert host[0]["payload_hashes"] == device[0]["payload_hashes"]
    reduction = host[1]["sampled_peak_process_tree_mib"] - device[1]["sampled_peak_process_tree_mib"]
    versions.append(dict(version=version or "v1", host_guarded_peak_mib=host[1]["sampled_peak_process_tree_mib"],
                         device_guarded_peak_host_mib=device[1]["sampled_peak_process_tree_mib"],
                         guarded_peak_host_reduction_mib=reduction, useful_peak_reduction_passes=reduction >= 750,
                         host_seconds=host[1]["seconds"], device_seconds=device[1]["seconds"]))
    if version == "v3-":
        assert device[0]["checkpoint_array_host_mirror_bytes"] == 0
        by_phase = {row["phase"]: row for row in device[0]["samples"]}
        device_checkpoint_bytes = by_phase["checkpoints_saved"]["device_bytes_in_use"] - by_phase["template_loaded"]["device_bytes_in_use"]
        assert device_checkpoint_bytes >= device[0]["logical_checkpoint_bytes"]
        assert by_phase["checkpoints_released"]["device_bytes_in_use"] <= by_phase["template_loaded"]["device_bytes_in_use"] + 4096
assert not versions[0]["useful_peak_reduction_passes"] and not versions[1]["useful_peak_reduction_passes"]
assert versions[2]["useful_peak_reduction_passes"]
result = dict(status="passed", producer=ref(__file__), parents=parents, profiles=versions,
              exact_single_expression_store_override_verified=True, all_2192_restored_fields_bitwise=True,
              retained_checkpoint_host_mirror_bytes=0, device_checkpoint_allocation_bytes=device_checkpoint_bytes,
              logical_checkpoint_bytes=1027677056, new_ocean_steps=0, production_change_adopted=False,
              completed_case=False, seconds=time.perf_counter() - started,
              scope="Sixteen independent native payloads fit in GPU memory and pass every bitwise restore. The corrected profile saves over one GiB of guarded peak host RAM. Earlier verification-transfer profiles fail the unchanged 750-MiB useful-peak gate and remain preserved. This verifies storage feasibility; compiler RAM and matched native/annual adjoint workflow validation remain separate.")
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: result[key] for key in ("status", "device_checkpoint_allocation_bytes", "seconds")}))
