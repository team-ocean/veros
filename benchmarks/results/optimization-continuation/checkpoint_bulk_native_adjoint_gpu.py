"""Compare isolated checkpoint transfer implementations in actual native adjoints."""

from pathlib import Path
import ast
import hashlib
import json
import os
import time

root = Path(__file__).resolve().parent
pilot_path = root / "checkpoint-bulk-transfer-pilot-gpu/result.json"
pilot = json.loads(pilot_path.read_text())
assert pilot["status"] == "measured" and all(row["bitwise_equal"] for row in pilot["measurements"])
assert hashlib.sha256(Path(pilot["checkpoint_source"]["path"]).read_bytes()).hexdigest() == pilot["checkpoint_source"]["sha256"]
prototype_path = Path(pilot["prototype"]["path"])
assert hashlib.sha256(prototype_path.read_bytes()).hexdigest() == pilot["prototype"]["sha256"]
# Reuse the finite-source and two-iteration compatibility checks before any setup.
heat_producer = root / "public_tke_terminal_heat_optimization.py"
statements = ast.parse(heat_producer.read_text()).body
end = next(i for i, node in enumerate(statements) if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "directory")
parents = {"__file__": str(heat_producer)}
exec(compile(ast.Module(body=statements[:end], type_ignores=[]), str(heat_producer), "exec"), parents)
zero, preflight = parents["zero"], parents["preflight"]
directory = root / "checkpoint-bulk-native-adjoint-gpu"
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
from veros.adjustment import ImplicitResponse
from veros.ocean_response import OceanMap


def reject(*args, **kwargs):
    raise AssertionError("Finite checkpoint benchmark must not construct an adjusted response")


ImplicitResponse.__init__ = OceanMap.__init__ = reject
OriginalCheckpointStore = checkpointing.CheckpointStore
namespace = dict(vars(checkpointing))
exec(compile(prototype_path.read_text(), str(prototype_path), "exec"), namespace)
BulkCheckpointStore = namespace["BulkCheckpointStore"]
config = dict(zero["config"], artifact_directory=str(directory))
started = time.perf_counter()
paths = [pilot_path, root / "public-tke-terminal-objective/result.json", root / "public-tke-terminal-heat-second-step/result.json"]
report = dict(status="running", config=config, producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), parents=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths], provenance=collect(config, source_directory=directory / "sources"), measurements=[], steps=120, ram_checkpoints=16, rounds=4, adopted=False, completed_case=False, scope="Actual native 120-day public terminal-heat adjoints from the exact fixed 360-day prepared carry and second accepted forcing control. Alternate the unchanged store and isolated batched-transfer prototype, with identical binomial schedules, arithmetic, objective and full physical/control gradients. Include the control pullback and synchronized native work in timings. Bitwise full endpoint, gradient and parameter-gradient checks accompany every measured run. This is not a measured 3600-day speedup or a matrix case.")


def save():
    report["seconds"] = time.perf_counter()-started
    write_result(output, report)


def host_arrays(result, gradient):
    return [np.asarray(leaf) for leaf in jax.tree.leaves((result.value, result.final, result.gradient, result.parameter_gradient, gradient))]


save()
ocean = ResearchOcean(config, CASES["perturbation_trajectory"])
record = zero["initial_snapshot"]
assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
with np.load(record["path"]) as archive:
    ocean.initial = ocean.prepared.replace_variables(ocean.initial, **{name: jnp.asarray(archive[name]) for name in ocean.initial.variables.fields()})
assert int(float(ocean.initial.variables.time)/ocean.dt) == 360
response = Response(ocean, (2, 3, 6, 7), config)
provider = response.finite_provider()
point = jnp.asarray(preflight["heat_controls"], dtype=jnp.float64)
(initial, parameters), pullback = jax.vjp(lambda z: provider.controls(z, 0, 0), point)
jax.block_until_ready((initial, parameters))
feature = response.terminal_feature(ocean.heat_index, scale=-1, offset=zero["terminal_loss"]["baseline_heat"])
state_bytes = OriginalCheckpointStore(initial, ram_checkpoints=16).state_bytes
assert state_bytes == 63137048
report.update(state_bytes=state_bytes, controls=point.tolist())
save()


def run(Store, steps):
    checkpointing.CheckpointStore = Store
    try:
        begin = time.perf_counter()
        result = feature.driver.value_and_grad(initial, parameters=parameters, n_steps=steps, schedule=checkpointing.BinomialSchedule(steps, ram_checkpoints=16), max_checkpoint_ram_bytes=16*state_bytes)
        gradient = pullback((result.gradient, result.parameter_gradient))[0]
        jax.block_until_ready((result, gradient))
        return result, gradient, time.perf_counter()-begin
    finally:
        checkpointing.CheckpointStore = OriginalCheckpointStore


for Store in (OriginalCheckpointStore, BulkCheckpointStore):
    run(Store, 8)
reference_arrays, reference_statistics = None, None
for repeat in range(4):
    ordering = (("host", OriginalCheckpointStore), ("bulk", BulkCheckpointStore))
    if repeat % 2:
        ordering = ordering[::-1]
    for label, Store in ordering:
        report["phase"] = f"round_{repeat}_{label}"
        save()
        result, gradient, seconds = run(Store, 120)
        arrays = host_arrays(result, gradient)
        if reference_arrays is None:
            reference_arrays = [array.copy() for array in arrays]
            reference_statistics = result.statistics
            assert all(np.isfinite(array).all() for array in arrays if array.dtype != jax.dtypes.float0)
        assert len(arrays) == len(reference_arrays)
        assert all(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes() for a,b in zip(arrays, reference_arrays))
        assert result.statistics == reference_statistics
        report["measurements"].append(dict(repeat=repeat, method=label, seconds=seconds, bitwise_equal=True, control_gradient=np.asarray(gradient).tolist(), value=float(result.value), statistics=result.statistics))
        save()
        print(json.dumps(dict(repeat=repeat, method=label, seconds=seconds)), flush=True)
medians = {name: float(np.median([row["seconds"] for row in report["measurements"] if row["method"] == name])) for name in ("host", "bulk")}
report.update(status="measured", phase="complete", median_adjoint_seconds=medians, native_speedup=medians["host"]/medians["bulk"], native_time_reduction=1-medians["bulk"]/medians["host"])
save()
