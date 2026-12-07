"""Reconstruct the public-API native inverse with device checkpoints."""

from pathlib import Path
import ast
import copy
import hashlib
import inspect
import json
import textwrap
import time
import zipfile

import numpy as np
from veros.checkpointing import CheckpointStore

root = Path(__file__).resolve().parent
output = root / "geometry-device-checkpoint-verification.json"
assert not output.exists()
started = time.perf_counter()


def ref(path):
    path = Path(path)
    with path.open("rb") as stream:
        return dict(path=str(path), sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def verify(item):
    assert ref(item["path"])["sha256"] == item["sha256"], item["path"]


paths = [root / name for name in ("geometry-inverse-device-checkpoint-composition-gpu/result.json",
         "geometry-inverse-device-checkpoint-composition-gpu-guard.json", "geometry-device-checkpoint-composition-experiment.json",
         "geometry-inverse-selective-backend-opt0-composition-gpu/result.json", "geometry-selective-composition-verification.json",
         "native-reverse-api-source-compatibility.json", "checkpoint-device-memory-verification.json")]
new, guard, spec, host, host_proof, implementation, memory = [json.loads(path.read_text()) for path in paths]
assert new["status"] == host["status"] == "measured"
assert all(report["status"] == "passed" for report in (host_proof, implementation, memory))
for item in (new["producer"], new["parent"], new["host_reference"], new["implementation_compatibility"], new["public_native_regression"], spec["producer"]):
    verify(item)
assert "status" not in guard and "stop_reason" not in guard
budget = guard["resource_budget"]
for key in ("timeout_seconds", "process_memory_mib", "available_reserve_mib"):
    assert budget[key] == spec["budget"][key]
assert budget["sampled_peak_process_tree_mib"] < budget["process_memory_mib"] and budget["seconds"] < budget["timeout_seconds"]
assert new["config"]["ram_checkpoints"] == 16 and new["config"]["checkpoint_storage"] == "device_prototype"
assert new["config"]["reverse_backend_optimization_level"] == 0
assert new["reverse_compiler_options"] == {"xla_backend_optimization_level": 0}
for name, value in host["config"].items():
    if name not in ("artifact_directory", "ram_checkpoints"):
        assert new["config"][name] == value, name
archive_path = Path(new["provenance"]["source_snapshot"])
with zipfile.ZipFile(archive_path) as archive:
    for name, digest in new["provenance"]["source_sha256"].items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == digest, name
        if not name.endswith("/triage.py"):
            assert ref(name)["sha256"] == digest, name
for item in implementation["changes"]:
    assert new["provenance"]["source_sha256"][item["path"]] == item["after_sha256"]
override = new["checkpoint_store_override"]
verify(override["original_source"])
verify(override["generated_source"])
expected = ast.parse(textwrap.dedent(inspect.getsource(CheckpointStore.save)))
changed = 0
for node in ast.walk(expected):
    if isinstance(node, ast.Assign) and ast.unparse(node.value) == "[np.array(leaf, copy=True) for leaf in jax.device_get(leaves)]":
        node.value = ast.parse("[jax.device_put(leaf, device=device, may_alias=False) for leaf in leaves]", mode="eval").body
        changed += 1
assert changed == 1
actual = ast.parse(Path(override["generated_source"]["path"]).read_text())
assert ast.dump(expected) == ast.dump(actual)

boundaries = []
for actual in new["tangents"]:
    previous = next(row for row in host["tangents"] if row["boundary"] == actual["boundary"])
    for item in (actual["arrays"], previous["arrays"]):
        verify(item)
    with np.load(actual["arrays"]["path"]) as a, np.load(previous["arrays"]["path"]) as b:
        assert set(a.files) == set(b.files) and len(a.files) == 248
        assert all(a[name].tobytes() == b[name].tobytes() for name in a.files)
    boundaries.append(dict(boundary=actual["boundary"], primal_fields_bitwise=124, tangent_fields_bitwise=124))
assert [row["boundary"] for row in boundaries] == [0,10,20,30]
windows = []
for actual in new["windows"]:
    previous = next(row for row in host["windows"] if row["start"] == actual["start"])
    for item in (actual["arrays"], previous["arrays"]):
        verify(item)
    frames = [next(row["arrays"]["path"] for row in new["tangents"] if row["boundary"] == boundary)
              for boundary in (actual["start"], actual["end"])]
    with np.load(actual["arrays"]["path"]) as a, np.load(previous["arrays"]["path"]) as b, np.load(frames[0]) as before, np.load(frames[1]) as after:
        assert set(a.files) == set(b.files) and len(a.files) == 248
        assert all(a[name].tobytes() == b[name].tobytes() for name in a.files)
        names = [name.removeprefix("gradient_") for name in a.files if name.startswith("gradient_")]
        forward = float(np.sum([np.sum(a["terminal_" + name].astype(np.longdouble) * after["tangent_" + name].astype(np.longdouble), dtype=np.longdouble) for name in names], dtype=np.longdouble))
        reverse = float(np.sum([np.sum(a["gradient_" + name].astype(np.longdouble) * before["tangent_" + name].astype(np.longdouble), dtype=np.longdouble) for name in names], dtype=np.longdouble))
    assert np.isclose(forward, actual["jvp_contraction"], rtol=1e-15, atol=1e-15)
    assert np.isclose(reverse, actual["adjoint_contraction"], rtol=1e-15, atol=1e-15)
    assert np.isclose(forward, reverse, rtol=1e-5, atol=1e-9)
    assert actual["parameter_gradient"] == previous["parameter_gradient"]
    stats = actual["checkpoint_statistics"]
    assert stats["reverse_compiler_options"] == {"xla_backend_optimization_level": 0}
    assert stats["peak_ram_checkpoints"] == 10 and stats["peak_ram_bytes"] == 10 * stats["state_bytes"]
    assert actual["logical_ram_checkpoint_location"] == "gpu"
    assert actual["device_memory_stats"]["peak_bytes_in_use"] <= spec["budget"]["device_active_byte_cap_at_window_boundaries"]
    windows.append(dict(start=actual["start"], end=actual["end"], jvp=forward, adjoint=reverse,
                        carry_gradient_and_terminal_fields_bitwise=248, parameter_gradients_bitwise=True,
                        peak_device_checkpoint_slots=stats["peak_ram_checkpoints"], logical_device_checkpoint_bytes=stats["peak_ram_bytes"]))
assert len(windows) == 3
contraction = float(np.dot(np.asarray(new["gradient"]), np.asarray(new["direction"])))
assert np.isclose(contraction, new["jvp"], rtol=1e-5, atol=1e-9)
assert np.array_equal(np.asarray(new["gradient"]), np.asarray(host["gradient"]))
assert new["jvp_value"] == new["vjp_value"] == host["jvp_value"] == 1.0
assert new["all_host_gradients_bitwise"] and new["scoped_composition_passes"]
assert new["peak_device_bytes_in_use"] <= spec["budget"]["device_active_byte_cap_at_window_boundaries"]
result = dict(status="passed", producer=ref(__file__), parents=[ref(path) for path in paths],
              boundaries=boundaries, windows=windows, control_gradient_bitwise_host=True,
              original_rtol=1e-5, original_atol=1e-9, native_jvp=new["jvp"], native_adjoint=contraction,
              public_API_reverse_compiler_options_verified=True, exact_single_expression_store_override_verified=True,
              resource_budget=budget, peak_device_bytes_in_use=new["peak_device_bytes_in_use"],
              storage_capacity=16, maximum_simultaneously_used_slots=10,
              new_ocean_steps=0, completed_case=False, device_storage_production_change_adopted=False,
              seconds=time.perf_counter() - started,
              scope="The current public reverse-only compiler option and prototype GPU checkpoint copies pass the native thirty-day zero-control inverse transpose and all three windows. Every saved boundary, cotangent, carry gradient, parameter gradient and control gradient matches the validated host reference bitwise. Ten slots are used within the sixteen-slot capacity. This is not a matched end-to-end memory or speed comparison with host storage, an annual inference result, or a completed geometry program.")
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: result[key] for key in ("status", "native_jvp", "native_adjoint", "peak_device_bytes_in_use", "seconds")}))
