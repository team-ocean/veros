"""Measure the original global adjusted-geometry program with native progress."""

from pathlib import Path
import hashlib
import json
import os
import sys
import time

kind = sys.argv[1]
assert kind in ("equilibrium", "seasonal")
device = sys.argv[2] if len(sys.argv) > 2 else "cpu"
assert device in ("cpu", "gpu")
root = Path(__file__).resolve().parent
directory = root / ("geometry-" + kind + "-current")
output = directory / "result.json"
assert not directory.exists()
directory.mkdir()
progress_path = directory / "progress.json"
os.environ.update(
    JAX_PLATFORMS="cuda,cpu" if device == "gpu" else "cpu",
    XLA_PYTHON_CLIENT_PREALLOCATE="false",
    JAX_COMPILATION_CACHE_DIR=".cache/optimization-debug/resume/jax-" + device,
)
import numpy as np
from benchmarks.ad_demos.__main__ import worker, write_result
from veros.adjustment import ImplicitResponse

started = time.perf_counter()
progress = dict(
    status="running",
    producer=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
    response=kind,
    device=device,
    engines=[],
    scope="The original global/default adjusted geometry program, unchanged root, stability, sensitivity "
    "and scientific gates. Wrappers record native map and product work; no convergence override, "
    "precomputed spectrum or alternate physical policy is installed.",
)


def save():
    progress["seconds"] = time.perf_counter() - started
    write_result(progress_path, progress)


original_init = ImplicitResponse.__init__


def measured_init(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    mapping, product = self.mapping, self.product
    row = dict(map_calls=0, products=0, maps=[])
    progress["engines"].append(row)
    save()

    def measured_map(state, inputs):
        row["map_calls"] += 1
        mapped = mapping(state, inputs)
        residual = float(np.max(abs(np.asarray(mapped) - state)))
        row["maps"].append(dict(call=row["map_calls"], residual=residual))
        row["last_linear_solve"] = self.last_linear_solve
        save()
        print(json.dumps(dict(kind=kind, map=row["map_calls"], residual=residual)), flush=True)
        return mapped

    def measured_product(state, inputs, direction, input_direction):
        row["products"] += 1
        if row["products"] % 25 == 0:
            row["state_size"] = state.size
            row["linear_solves"] = self.linear_solve_count
            row["last_linear_solve"] = self.last_linear_solve
            save()
            print(json.dumps(dict(kind=kind, products=row["products"], state_size=state.size)), flush=True)
        return product(state, inputs, direction, input_direction)

    self.mapping, self.product = measured_map, measured_product


ImplicitResponse.__init__ = measured_init
save()
worker(
    "geometry_" + kind,
    dict(
        setup="global_4deg", mode="study", physics="default", device=device,
        steps=None, spinup_steps=0, neutral_policy="nonstable", ram_checkpoints=4, disk_checkpoints=0,
    ),
    output,
)
report = json.loads(output.read_text())
progress["status"] = report["status"]
save()
report["producer"] = progress["producer"]
report["progress"] = dict(path=str(progress_path), sha256=hashlib.sha256(progress_path.read_bytes()).hexdigest())
write_result(output, report)
