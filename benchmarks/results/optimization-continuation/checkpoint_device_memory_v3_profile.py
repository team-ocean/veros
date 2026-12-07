"""Compare host and device checkpoint copies of a saved full native payload."""

from pathlib import Path
import ast
import copy
import ctypes
import gc
import hashlib
import inspect
import json
import os
import textwrap
import time

root = Path(__file__).resolve().parent
storage = os.environ["VEROS_CHECKPOINT_PROFILE_STORAGE"]
assert storage in ("host", "device")
directory = root / ("checkpoint-memory-v3-" + storage)
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false")
from benchmarks.ad_demos.baseline import configure
configure("gpu")
import jax
import numpy as np
import psutil
from veros import checkpointing

started = time.perf_counter()


def ref(path):
    path = Path(path)
    with path.open("rb") as stream:
        return dict(path=str(path), sha256=hashlib.file_digest(stream, "sha256").hexdigest())


capture_path = root / "geometry-native-post-momentum-capture-gpu/result.json"
capture = json.loads(capture_path.read_text())
snapshot = next(row["arrays"] for row in capture["snapshots"] if row["label"] == "baseline")
assert ref(snapshot["path"])["sha256"] == snapshot["sha256"]
assert jax.default_backend() == "gpu"
device = jax.devices("gpu")[0]
report = dict(status="running", storage=storage, producer=ref(__file__), snapshot=snapshot,
              checkpoint_source=ref(checkpointing.__file__), checkpoint_count=16, samples=[],
              new_ocean_steps=0, completed_case=False)


def measure(phase):
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    stats = device.memory_stats()
    report["samples"].append(dict(phase=phase, rss_mib=psutil.Process().memory_info().rss / 1024**2,
                                  device_bytes_in_use=stats.get("bytes_in_use"),
                                  device_peak_bytes_in_use=stats.get("peak_bytes_in_use")))
    report["seconds"] = time.perf_counter() - started
    output.write_text(json.dumps(report, indent=2) + "\n")


measure("initialized")
with np.load(snapshot["path"]) as arrays:
    template = {name: jax.device_put(arrays[name], device=device) for name in arrays.files}
jax.block_until_ready(template)
hashes = {name: hashlib.sha256(np.asarray(value).tobytes()).hexdigest() for name, value in template.items()}
report["payload_fields"] = len(template)
report["payload_bytes"] = sum(value.nbytes for value in template.values())
report["payload_hashes"] = hashes
measure("template_loaded")
store_class = checkpointing.CheckpointStore
if storage == "device":
    method = ast.parse(textwrap.dedent(inspect.getsource(store_class.save)))
    modified = copy.deepcopy(method)
    replacements = 0
    for node in ast.walk(modified):
        if not isinstance(node, ast.Assign) or not any(isinstance(target, ast.Name) and target.id == "data" for target in node.targets):
            continue
        if ast.unparse(node.value) == "[np.array(leaf, copy=True) for leaf in jax.device_get(leaves)]":
            node.value = ast.parse("[jax.device_put(leaf, device=device, may_alias=False) for leaf in leaves]", mode="eval").body
            replacements += 1
    assert replacements == 1
    generated = directory / "device_checkpoint_save.py"
    generated.write_text(ast.unparse(ast.fix_missing_locations(modified)) + "\n")
    namespace = dict(vars(checkpointing), device=device)
    exec(compile(modified, str(generated), "exec"), namespace)
    store_class = type("DeviceCheckpointStore", (store_class,), dict(save=namespace["save"]))
    report["controlled_override"] = dict(generated_source=ref(generated), change="Only replace the RAM leaf-copy expression with nonaliasing copies on the explicit GPU. Schedule, schema checks, slot/byte limits, restore and drop are unchanged.", production_change_adopted=False)
with store_class(template, ram_checkpoints=16) as store:
    for index in range(16):
        store.save(index, template, storage="ram")
        jax.block_until_ready(store._checkpoints[index][1])
    report["logical_checkpoint_bytes"] = store.statistics["peak_ram_bytes"]
    assert report["logical_checkpoint_bytes"] == 16 * report["payload_bytes"]
    if storage == "device":
        leaves = jax.tree.leaves(template)
        selected = max(range(len(leaves)), key=lambda index: leaves[index].nbytes)
        pointers = [store._checkpoints[index][1][selected].unsafe_buffer_pointer() for index in range(16)]
        assert len(set(pointers)) == 16 and leaves[selected].unsafe_buffer_pointer() not in pointers
        report["distinct_device_checkpoint_buffers"] = 16
    measure("checkpoints_saved")
    checked = 0
    for index in range(16):
        restored = store.restore(index)
        for name, value in restored.items():
            validation_copy = jax.device_put(value, device=device, may_alias=False)
            assert validation_copy.unsafe_buffer_pointer() != value.unsafe_buffer_pointer()
            assert hashlib.sha256(np.asarray(validation_copy).tobytes()).hexdigest() == hashes[name], (index, name)
            del validation_copy
            assert value.dtype == template[name].dtype and value.shape == template[name].shape
            checked += 1
        del restored
    report["bitwise_restored_fields"] = checked
    if storage == "device":
        report["checkpoint_array_host_mirror_bytes"] = sum(leaf._npy_value.nbytes for _, data, _ in store._checkpoints.values() for leaf in data if leaf._npy_value is not None)
    measure("restores_verified")
    for index in range(16):
        store.drop(index)
    report["store_empty_after_drop"] = not store._checkpoints
measure("checkpoints_released")
report.update(status="measured", scope="Sixteen independent checkpoint copies of the complete 137-field saved native four-degree payload, with every restored field checked bitwise. This measures storage feasibility and host/device memory, not compilation offload or a verified full annual adjoint workflow. Validation uses a distinct temporary GPU copy before reading each leaf on the host, so the retained checkpoint array is not converted to NumPy.")
measure("complete")
print(json.dumps({key: report[key] for key in ("status", "storage", "payload_bytes", "logical_checkpoint_bytes", "bitwise_restored_fields", "seconds")}))
