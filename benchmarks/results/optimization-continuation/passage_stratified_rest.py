"""Matched stratified zero-mixing controls and hydrostatic reconstruction."""

import gc
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

os.environ.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  XLA_PYTHON_CLIENT_MEM_FRACTION="0.65",
                  XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1")
from benchmarks.ad_demos.baseline import configure

configure("gpu")
import jax
import numpy as np
from benchmarks.ad_demos import passage_response
from benchmarks.ad_demos.provenance import collect, file_hash
from veros.core.external.solve_pressure import prepare_forcing

root = Path(__file__).resolve().parent
spec_path = root / "passage-stratified-rest-specification.json"
spec = json.loads(spec_path.read_text())
directory = root / "passage-stratified-rest-gpu"
directory.mkdir(exist_ok=False)
started = time.perf_counter()
report = dict(status="running", specification=dict(path=str(spec_path), sha256=file_hash(spec_path)),
              producer=dict(path=str(Path(__file__).resolve()), sha256=file_hash(__file__)),
              provenance=collect(dict(setup="passage_stratified_rest"), source_directory=directory / "sources"),
              runs=[], checks=[], ordinary_steps=0, derivative_products=0, completed_matrix_case=False)


def save():
    report["seconds"] = time.perf_counter() - started
    (directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def snapshot(label, variables):
    path = directory / (label + ".npz")
    np.savez_compressed(path, **{name: np.asarray(value) for name, value in variables.items()})
    return dict(path=str(path), sha256=file_hash(path))


save()
try:
    for refinement in (1, 2, 4):
        model = passage_response.simulation(refinement=refinement, contrast_k=0)
        state, vs = model.state, model.state.variables
        with state.settings.unlock():
            state.settings.kappaH_0 = 0
        row = dict(refinement=refinement, settings=dict(state.settings.items()),
                   initial=snapshot(f"r{refinement}-initial", vs), samples=[])
        report["runs"].append(row)
        # This kernel forms hydrostatic pressure and its acceleration before
        # the surface-pressure solve. Its output does not mutate this state.
        update, forcing = prepare_forcing(state)
        path = directory / f"r{refinement}-hydrostatic.npz"
        np.savez_compressed(path, **{name: np.asarray(value) for name, value in update._asdict().items()},
                            forcing=np.asarray(forcing))
        row["hydrostatic"] = dict(path=str(path), sha256=file_hash(path))
        row["initial_hydrostatic_acceleration_m_s2"] = max(
            float(np.max(abs(np.asarray(getattr(update, name)[2:-2, 2:-2, :, vs.tau])))) for name in ("du", "dv"))
        initial_temp = np.asarray(vs.temp[..., vs.tau]).copy()
        prepared = model.prepare_integrator(record_diagnostics=(), checkpoint=True)
        carry = prepared.pack(state)
        step = jax.jit(lambda c: prepared.step(c)[0])
        steps = 48 * refinement
        for index in range(steps):
            carry = step(carry)
            report["ordinary_steps"] += 1
            assert report["ordinary_steps"] <= spec["budget"]["maximum_ordinary_steps"]
            if index + 1 not in (1, 2, 16, steps):
                continue
            cvs = carry.variables
            speed = max(float(np.max(abs(np.asarray(getattr(cvs, name))))) for name in ("u", "v", "w"))
            change = float(np.max(abs(np.asarray(cvs.temp[..., cvs.tau]) - initial_temp)))
            flow = np.asarray(passage_response.diagnostics(cvs, refinement=refinement,
                           dt_seconds=300 / refinement)).tolist()
            row["samples"].append(dict(step=index + 1, maximum_speed_m_s=speed,
                                        maximum_temperature_change_k=change, flow_sv=flow))
            assert np.isfinite(speed) and np.isfinite(change)
            save()
        row["endpoint"] = snapshot(f"r{refinement}-endpoint", carry.variables)
        passed = all(sample["maximum_speed_m_s"] <= 1e-12 and sample["maximum_temperature_change_k"] <= 1e-12
                     for sample in row["samples"])
        report["checks"].append(dict(name=f"r{refinement} stratified zero-mixing rest", passed=passed))
        row["device_memory"] = jax.devices("gpu")[0].memory_stats()
        save()
        del model, state, vs, update, forcing, prepared, carry, step, cvs
        jax.clear_caches()
        gc.collect()
    report.update(status="measured", decision="Reconstruct hydrostatic pressure and compare partial/whole-cell rest before any remedy or further refinement.")
except Exception as error:
    report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
finally:
    save()
print(json.dumps(dict(status=report["status"], seconds=report["seconds"])), flush=True)
