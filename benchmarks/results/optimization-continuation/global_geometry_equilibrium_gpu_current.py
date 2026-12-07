"""Measure the original global adjusted-geometry program with native progress."""

from pathlib import Path
import hashlib
import json
import os
import sys
import time

kind = "equilibrium"
assert kind in ("equilibrium", "seasonal")
device = "gpu"
assert device in ("cpu", "gpu")
root = Path(__file__).resolve().parent
directory = root / ("geometry-" + kind + "-gpu-current")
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


from scipy.sparse import linalg as sparse_linalg
original_gmres = sparse_linalg.gmres

def measured_gmres(*args, **kwargs):
    assert kwargs.get("callback") is None
    row = dict(iterations=0, residuals=[])
    progress.setdefault("gmres", []).append(row)
    def callback(residual):
        row["iterations"] += 1
        row["residuals"].append(float(residual))
        if row["iterations"] % 25 == 0:
            save()
            print(json.dumps(dict(kind=kind, krylov_iteration=row["iterations"], relative_residual=float(residual))), flush=True)
    result = original_gmres(*args, **dict(kwargs, callback=callback, callback_type="pr_norm"))
    row["info"] = int(result[1])
    save()
    return result

sparse_linalg.gmres = measured_gmres

original_init = ImplicitResponse.__init__


def measured_init(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    mapping, product, linear_solve = self.mapping, self.product, self.linear_solve
    row = dict(map_calls=0, products=0, maps=[], state_tolerance=self.tolerance,
               max_iterations=self.max_iterations, warmup=self.warmup)
    progress["engines"].append(row)
    save()

    def measured_map(state, inputs):
        row["map_calls"] += 1
        mapped = mapping(state, inputs)
        residual = float(np.max(abs(np.asarray(mapped) - state)))
        row["maps"].append(dict(call=row["map_calls"], residual=residual))
        if residual < self.tolerance * 0.1 and "converged_root" not in row:
            checkpoint = directory / f"engine-{len(progress['engines'])}-converged-root.npz"
            np.savez_compressed(checkpoint, state=np.asarray(state), mapped=np.asarray(mapped), inputs=np.asarray(inputs))
            row["converged_root"] = dict(path=str(checkpoint), sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        if row["map_calls"] == self.warmup + 1:
            checkpoint = directory / f"engine-{len(progress['engines'])}-initial-root.npz"
            np.savez_compressed(checkpoint, state=np.asarray(state), mapped=np.asarray(mapped), inputs=np.asarray(inputs))
            row["root_checkpoint"] = dict(path=str(checkpoint), sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            mask = np.asarray(self.state_mask(inputs))
            row["active_coordinates"] = int(mask.sum())
            row["full_coordinates"] = int(mask.size)
            row["active_mask_sha256"] = hashlib.sha256(mask.tobytes()).hexdigest()
            assert np.all(np.asarray(mapped)[~mask] == 0)
            dry = np.asarray(self.product(state, inputs, (~mask).astype(state.dtype), np.zeros_like(inputs)))
            row["native_dry_product_zero"] = bool(np.all(dry == 0))
            assert row["native_dry_product_zero"]
        row["last_linear_solve"] = self.last_linear_solve
        save()
        print(json.dumps(dict(kind=kind, map=row["map_calls"], residual=residual)), flush=True)
        return mapped

    def measured_product(state, inputs, direction, input_direction):
        row["products"] += 1
        if row.get("checkpoint_map_call") != row["map_calls"]:
            checkpoint = directory / f"engine-{len(progress['engines'])}-map-{row['map_calls']}-linear-state.npz"
            np.savez_compressed(checkpoint, state=np.asarray(state), inputs=np.asarray(inputs))
            row["latest_linear_state"] = dict(path=str(checkpoint), sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            row["checkpoint_map_call"] = row["map_calls"]
            save()
        result = product(state, inputs, direction, input_direction)
        if row["products"] <= 5 or row["products"] % 25 == 0:
            values = np.asarray(result)
            row.setdefault("product_measurements", []).append(dict(
                call=row["products"], finite=bool(np.isfinite(values).all()),
                maximum=float(np.max(abs(values))),
            ))
            if row["products"] <= 5 and self.state_mask is not None:
                mask = np.asarray(self.state_mask(inputs))
                row["product_measurements"][-1]["inactive_maximum"] = float(np.max(abs(values[~mask]), initial=0))
                assert row["product_measurements"][-1]["inactive_maximum"] == 0
        if row["products"] % 25 == 0:
            row["state_size"] = state.size
            row["linear_solves"] = self.linear_solve_count
            row["last_linear_solve"] = self.last_linear_solve
            row["last_stability"] = self.last_stability
            save()
            print(json.dumps(dict(kind=kind, products=row["products"], state_size=state.size)), flush=True)
        return result

    def measured_linear_solve(state, inputs, rhs, **options):
        solution, residual, info = linear_solve(state, inputs, rhs, **options)
        completed = row.setdefault("completed_linear_solves", [])
        checkpoint = directory / f"engine-{len(progress['engines'])}-linear-{len(completed)+1}.npz"
        np.savez_compressed(checkpoint, state=state, inputs=inputs, rhs=rhs, solution=solution)
        completed.append(dict(
            checkpoint=dict(path=str(checkpoint), sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()),
            residual=residual, info=info, options=options, diagnostics=self.last_linear_solve,
        ))
        save()
        return solution, residual, info

    self.mapping, self.product, self.linear_solve = measured_map, measured_product, measured_linear_solve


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
