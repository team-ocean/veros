"""Benchmark batched checkpoint transfers on a complete public ocean carry."""

from pathlib import Path
import ast
import copy
import gc
import hashlib
import json
import os
import time

root = Path(__file__).resolve().parent
directory = root / "checkpoint-bulk-transfer-pilot-gpu"
assert not directory.exists()
directory.mkdir()
output = directory / "result.json"
os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-gpu")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import jax.numpy as jnp
import numpy as np
import veros.checkpointing as checkpointing
from benchmarks.ad_demos.__main__ import write_result
from benchmarks.ad_demos.matrix import CASES
from benchmarks.ad_demos.provenance import collect
from benchmarks.ad_demos.research_ocean import ResearchOcean
from benchmarks.ad_demos.responses import Response

parent_path = root / "public-tke-terminal-objective/result.json"
parent = json.loads(parent_path.read_text())
config = dict(parent["config"], artifact_directory=str(directory))
source_path = Path("veros/checkpointing.py")
program = ast.parse(source_path.read_text())
prototype = copy.deepcopy(next(node for node in program.body if isinstance(node, ast.ClassDef) and node.name == "CheckpointStore"))
prototype.name = "BulkCheckpointStore"
changed = 0
for node in ast.walk(prototype):
    if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.ListComp):
        continue
    if ast.unparse(node.value) == "[np.array(jax.device_get(leaf), copy=True) for leaf in leaves]":
        node.value = ast.parse("[np.array(leaf, copy=True) for leaf in jax.device_get(leaves)]", mode="eval").body
        changed += 1
    elif ast.unparse(node.value) == "[jax.device_put(leaf) for leaf in data]":
        node.value = ast.parse("jax.device_put(data)", mode="eval").body
        changed += 1
assert changed == 2
module = ast.fix_missing_locations(ast.Module(body=[prototype], type_ignores=[]))
prototype_path = directory / "bulk-checkpoint-store.py"
prototype_path.write_text(ast.unparse(module)+"\n")
namespace = dict(vars(checkpointing))
exec(compile(prototype_path.read_text(), str(prototype_path), "exec"), namespace)
BulkCheckpointStore = namespace["BulkCheckpointStore"]
started = time.perf_counter()
report = dict(status="running", config=config, producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parent=dict(path=str(parent_path), sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()), checkpoint_source=dict(path=str(source_path), sha256=hashlib.sha256(source_path.read_bytes()).hexdigest()), prototype=dict(path=str(prototype_path), sha256=hashlib.sha256(prototype_path.read_bytes()).hexdigest()), provenance=collect(config, source_directory=directory / "sources"), measurements=[], slots=8, repeats=4, new_ocean_steps=0, completed_case=False, adopted=False, scope="Compare the actual CheckpointStore with an isolated two-assignment prototype that batches device_get/device_put across leaves. Use a complete public carry, fresh GPU copies before each measurement, serialized restores, and bitwise full-tree checks. Transfer timings do not establish end-to-end adjoint performance or authorize adoption.")


def save():
    report["seconds"] = time.perf_counter()-started
    write_result(output, report)


save()
ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
record = parent["initial_snapshot"]
assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
with np.load(record["path"]) as archive:
    ocean.initial = ocean.prepared.replace_variables(ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()})
provider = Response(ocean, (2, 3, 6, 7), config).finite_provider()
template, _ = provider.controls(jnp.zeros(4, dtype=jnp.float64), 0, 0)
jax.block_until_ready(template)
reference = jax.tree.leaves(jax.device_get(template))
state_bytes = checkpointing.CheckpointStore(template, ram_checkpoints=8).state_bytes
report.update(state_bytes=state_bytes, leaves=len(reference))
save()
assert state_bytes == 63137048


def fresh():
    result = jax.tree.map(lambda leaf: leaf.copy(), template)
    jax.block_until_ready(result)
    return result


for Store in (checkpointing.CheckpointStore, BulkCheckpointStore):
    with Store(template, ram_checkpoints=1) as store:
        store.save(0, fresh(), storage="ram")
        jax.block_until_ready(store.restore(0))
for repeat in range(4):
    ordering = (("host", checkpointing.CheckpointStore), ("bulk", BulkCheckpointStore))
    if repeat % 2:
        ordering = ordering[::-1]
    for label, Store in ordering:
        samples = [fresh() for _ in range(8)]
        with Store(template, ram_checkpoints=8, max_ram_bytes=8*state_bytes) as store:
            begin = time.perf_counter()
            for index, sample in enumerate(samples):
                store.save(index, sample, storage="ram")
            save_seconds = time.perf_counter()-begin
            begin = time.perf_counter()
            restored = []
            for index in range(8):
                result = store.restore(index)
                jax.block_until_ready(result)
                restored.append(result)
            restore_seconds = time.perf_counter()-begin
            for result in restored:
                assert jax.tree.structure(result) == jax.tree.structure(template)
                actual = jax.tree.leaves(jax.device_get(result))
                assert len(actual) == len(reference)
                assert all(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes() for a,b in zip(actual, reference))
            report["measurements"].append(dict(repeat=repeat, method=label, save_seconds=save_seconds, restore_seconds=restore_seconds, bitwise_equal=True, statistics=dict(store.statistics)))
            save()
        del samples, restored, result, actual
        gc.collect()
timings = {name: [row for row in report["measurements"] if row["method"] == name] for name in ("host", "bulk")}
medians = {name: dict(save=float(np.median([r["save_seconds"] for r in rows])), restore=float(np.median([r["restore_seconds"] for r in rows]))) for name,rows in timings.items()}
report.update(status="measured", median_eight_slots_seconds=medians, transfer_speedup=sum(medians["host"].values())/sum(medians["bulk"].values()), projected_saved_transfer_seconds_per_3600_day_adjoint=(3525*(medians["host"]["save"]-medians["bulk"]["save"])+3674*(medians["host"]["restore"]-medians["bulk"]["restore"]))/8)
save()
