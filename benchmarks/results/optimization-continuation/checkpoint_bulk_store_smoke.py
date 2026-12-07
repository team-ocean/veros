"""Check the queued isolated checkpoint prototype before an ocean-size benchmark."""

from pathlib import Path
import ast
import copy
import hashlib
import json

from benchmarks.ad_demos.baseline import configure

configure("cpu")
import jax
import jax.numpy as jnp
import numpy as np
import veros.checkpointing as checkpointing

root = Path(__file__).resolve().parent
directory = root / "checkpoint-bulk-store-smoke"
assert not directory.exists()
directory.mkdir()
pilot = root / "checkpoint_bulk_transfer_pilot_gpu.py"
statements = ast.parse(pilot.read_text()).body
begin = next(i for i, node in enumerate(statements) if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "source_path")
end = next(i for i, node in enumerate(statements) if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "BulkCheckpointStore")
namespace = dict(Path=Path, ast=ast, copy=copy, checkpointing=checkpointing, directory=directory)
exec(compile(ast.Module(body=statements[begin:end+1], type_ignores=[]), str(pilot), "exec"), namespace)
BulkCheckpointStore = namespace["BulkCheckpointStore"]
template = dict(x=jnp.arange(12, dtype=jnp.float64).reshape(3, 4), y=(jnp.asarray([True, False]), jnp.asarray(7, dtype=jnp.int64)))
statistics = []
for Store in (checkpointing.CheckpointStore, BulkCheckpointStore):
    with Store(template, ram_checkpoints=1, disk_checkpoints=1, directory=directory) as store:
        for index, storage in enumerate(("ram", "disk")):
            store.save(index, template, storage=storage)
            result = jax.device_get(store.restore(index))
            assert jax.tree.structure(result) == jax.tree.structure(template)
            for actual, expected in zip(jax.tree.leaves(result), jax.tree.leaves(template)):
                expected = np.asarray(expected)
                assert actual.dtype == expected.dtype and actual.shape == expected.shape and actual.tobytes() == expected.tobytes()
            store.drop(index)
        statistics.append(dict(store.statistics))
assert statistics[0] == statistics[1]
report = dict(status="passed", producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), pilot=dict(path=str(pilot), sha256=hashlib.sha256(pilot.read_bytes()).hexdigest()), checkpoint_source=dict(path="veros/checkpointing.py", sha256=hashlib.sha256(Path("veros/checkpointing.py").read_bytes()).hexdigest()), statistics=statistics, new_ocean_steps=0, adopted=False, scope="Execute the exact queued AST prototype on CPU RAM and disk paths with nested floating, integer and boolean leaves. Verify full bitwise roundtrips and unchanged storage accounting. No ocean-size transfer timing or performance claim.")
(directory / "result.json").write_text(json.dumps(report, indent=2)+"\n")
print(report["status"])
